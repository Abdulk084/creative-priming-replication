"""Training rewards for Creative Priming (CP) and the two baselines (DGRPO, DARLING).

numpy only. Equation labels in the comments refer to paper/source/main.tex
(Albalak et al., "Creative Priming", arXiv 2611.11740).

Inputs are embeddings and scores that were computed elsewhere:
  - embeddings come from phi = Qwen3-Embedding-0.6B (any row-vector embedding works here),
  - rm_scores are RAW reward-model scores (Skywork-Reward-V2), scored on the ORIGINAL prompt,
  - judge_scores are J_CP already mapped to [0, 1] (Eq. judge).

Shape names used below:
  B       prompts in the batch
  G_cp    primers per prompt        (paper: 8)
  G_resp  responses per primer      (paper: 8)
  G       responses per prompt for the DGRPO / DARLING baselines (paper: 8)
  G_ref   reference responses per prompt (paper: 8, from the initial model)
  D       embedding dimension
"""

import numpy as np

_EPS = 1e-12


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------

def _unit(x):
    """Scale each row vector (last axis) to unit length."""
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    # GAP: the paper does not say how to treat an all-zero embedding. We leave it as zero,
    # so its cosine with anything is 0 and its distance to anything is 1.
    return x / np.maximum(norm, _EPS)


def cos_dist(A, B):
    """Clipped cosine distance d(a, b) = min(1, 1 - cos(a, b)), in [0, 1] (Section 2.2.1).

    A: [..., n, D], B: [..., m, D] (leading dims broadcast; a single vector [D] counts as [1, D]).
    Returns the pairwise distance matrix [..., n, m].
    The lower clip at 0 only removes float noise (1 - cos(x, x) can come out as -1e-16).
    """
    A = _unit(A)
    B = _unit(B)
    if A.ndim == 1:
        A = A[None, :]
    if B.ndim == 1:
        B = B[None, :]
    cos = A @ np.swapaxes(B, -1, -2)
    return np.clip(1.0 - cos, 0.0, 1.0)


def sigmoid_gate(q, T=-5.0, tau=1.0):
    """Logistic quality gate sigma((q - T) / tau), in (0, 1) (Eq. ck and Eq. rm_quality).

    q: raw reward-model score(s), any shape. T: threshold (paper -5.0). tau: temperature (paper 1.0).
    """
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")
    z = (np.asarray(q, dtype=np.float64) - T) / tau
    e = np.exp(-np.abs(z))  # never overflows
    out = np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
    return out[()] if out.ndim == 0 else out


def deviation(emb, ref_emb):
    """Mean distance from each embedding to a reference set (Eq. deviation, Eq. rm_deviation).

    emb: [..., N, D], ref_emb: [..., M, D] (leading dims broadcast). Returns [..., N] in [0, 1].
    Note: Eq. deviation divides by G_resp because the paper's reference set has G_resp = 8
    members; dividing by the actual reference-set size M is the same thing there.
    """
    return cos_dist(emb, ref_emb).mean(axis=-1)


def partition_diversity(partition_labels):
    """DARLING diversity D_i = (G - |partition(i)|) / (G - 1) (Section 2.2.2, Eq. rm_diversity note).

    partition_labels: [..., G] integer cluster ids from the equivalence classifier. Ids are arbitrary;
    only equality matters. |partition(i)| counts response i itself, so a singleton scores 1 and a
    response in a partition holding all G responses scores 0. Returns [..., G] in [0, 1].
    """
    labels = np.asarray(partition_labels)
    G = labels.shape[-1]
    if G < 2:
        raise ValueError(f"need at least 2 responses per group, got G={G}")
    same = labels[..., :, None] == labels[..., None, :]  # [..., G, G]
    size = same.sum(axis=-1)
    return (G - size) / (G - 1)


def group_advantages(r, delta=1e-4):
    """GRPO group-relative advantage A = (r - mean) / sqrt(var + delta), per row (Algorithm 1).

    r: [B, G] (or any [..., G]); statistics are over the last axis with the POPULATION variance
    (divide by G), exactly as written in Algorithms 1 to 3.
    GAP: delta is not given in the paper; default 1e-4 (RECIPE.md section 3). The main-text
    Eq. bg_grpo_adv writes plain std without delta; we follow the appendix algorithms.
    """
    r = np.asarray(r, dtype=np.float64)
    mu = r.mean(axis=-1, keepdims=True)
    var = r.var(axis=-1, keepdims=True)  # ddof=0, population variance
    return (r - mu) / np.sqrt(var + delta)


# --------------------------------------------------------------------------------------
# Creative Priming reward (one scalar per primer)
# --------------------------------------------------------------------------------------

def cp_primer_rewards(resp_emb, rm_scores, primer_emb, judge_scores, ref_emb=None,
                      use_deviation=True, T=-5.0, tau=1.0, inter_mask=None):
    """Creative Priming reward per primer (Eq. reward):

        Reward = C * D_intra * D_inter * J_CP * D_CP_intra * D_CP_inter

    resp_emb     [B, G_cp, G_resp, D]  embeddings of the responses each primer induced
    rm_scores    [B, G_cp, G_resp]     raw RM scores of those responses on the ORIGINAL prompt
    primer_emb   [B, G_cp, D]          embeddings of the primers
    judge_scores [B, G_cp]             J_CP in [0, 1] (Eq. judge; failed judge parse -> 0 upstream)
    ref_emb      [B, G_ref, D]         reference responses per prompt (needed if use_deviation)
    use_deviation: True -> C from Eq. ck / Eq. pdq; False -> C = Q_frac (Eq. quality).
    inter_mask   [B] bool or None (all True): which prompts' primers count as "the other prompts" in D_CP_inter.
                 False only for prompts withheld by the minors check (cp.minors_check fallback): their primers were
                 written for a placeholder, so they must not shape the other prompts' rewards.

    Returns a dict of [B, G_cp] arrays: reward, C, D_intra, D_inter, J_CP, D_CP_intra, D_CP_inter.
    """
    resp_emb = np.asarray(resp_emb, dtype=np.float64)
    rm_scores = np.asarray(rm_scores, dtype=np.float64)
    primer_emb = np.asarray(primer_emb, dtype=np.float64)
    J_CP = np.asarray(judge_scores, dtype=np.float64)

    if resp_emb.ndim != 4:
        raise ValueError(f"resp_emb must be [B, G_cp, G_resp, D], got shape {resp_emb.shape}")
    B, G_cp, G_resp, D = resp_emb.shape
    if rm_scores.shape != (B, G_cp, G_resp):
        raise ValueError(f"rm_scores must be {(B, G_cp, G_resp)}, got {rm_scores.shape}")
    if primer_emb.ndim != 3 or primer_emb.shape[:2] != (B, G_cp):
        raise ValueError(f"primer_emb must be [B={B}, G_cp={G_cp}, D], got {primer_emb.shape}")
    if J_CP.shape != (B, G_cp):
        raise ValueError(f"judge_scores must be {(B, G_cp)}, got {J_CP.shape}")
    if not np.all(np.isfinite(rm_scores)):
        raise ValueError("rm_scores contains NaN or inf")
    if not np.all((J_CP >= 0.0) & (J_CP <= 1.0)):
        raise ValueError("judge_scores must already be in [0, 1]")
    # GAP: the paper's equations are undefined for a single response (D_intra), a single primer
    # (D_inter, D_CP_intra) or a single prompt (D_CP_inter). We refuse instead of guessing.
    if G_resp < 2:
        raise ValueError(f"D_intra needs G_resp >= 2, got {G_resp}")
    if G_cp < 2:
        raise ValueError(f"D_inter and D_CP_intra need G_cp >= 2, got {G_cp}")
    if B < 2:
        raise ValueError(f"D_CP_inter needs at least 2 prompts in the batch, got B={B}")

    # ---- C: response creativity -------------------------------------------------------
    if use_deviation:
        if ref_emb is None:
            raise ValueError("use_deviation=True needs ref_emb [B, G_ref, D]")
        ref_emb = np.asarray(ref_emb, dtype=np.float64)
        if ref_emb.ndim != 3 or ref_emb.shape[0] != B or ref_emb.shape[2] != D:
            raise ValueError(f"ref_emb must be [B={B}, G_ref, D={D}], got {ref_emb.shape}")
        # Eq. deviation: Dev_k = mean_{Y_ref in R_ref} d(Y_resp^{j,i,k}, Y_ref)
        dev = deviation(resp_emb, ref_emb[:, None, :, :])          # [B, G_cp, G_resp]
        # Eq. ck: c_k = Dev_k * sigma((q_k - T) / tau);  Eq. pdq: C = mean_k c_k
        c = dev * sigmoid_gate(rm_scores, T, tau)
        C = c.mean(axis=-1)
    else:
        # Eq. quality: Q_frac = (1 / G_resp) * sum_k 1{q_k > T}   (hard indicator, strict >)
        C = (rm_scores > T).mean(axis=-1)

    # ---- D_intra: Eq. dintra, mean over the C(G_resp, 2) pairs k < k' of one primer ------
    within = cos_dist(resp_emb, resp_emb)                          # [B, G_cp, G_resp, G_resp]
    ku, kv = np.triu_indices(G_resp, k=1)
    D_intra = within[..., ku, kv].mean(axis=-1)                    # [B, G_cp]

    # ---- D_inter: Eq. dinter, this primer's responses vs the other primers' responses ----
    flat = resp_emb.reshape(B, G_cp * G_resp, D)
    across = cos_dist(flat, flat).reshape(B, G_cp, G_resp, G_cp, G_resp)
    block = across.sum(axis=(2, 4))                                # [B, G_cp, G_cp]: sum over k, k'
    other_primer = ~np.eye(G_cp, dtype=bool)                       # i' != i
    D_inter = (block * other_primer).sum(axis=-1) / ((G_cp - 1) * G_resp ** 2)

    # ---- D_CP_intra: Eq. cp_dintra, primer vs the other primers of the same prompt -------
    pd = cos_dist(primer_emb, primer_emb)                          # [B, G_cp, G_cp]
    D_CP_intra = (pd * other_primer).sum(axis=-1) / (G_cp - 1)

    # ---- D_CP_inter: Eq. cp_dinter, primer vs every primer of the other prompts ----------
    Dp = primer_emb.shape[2]
    all_p = primer_emb.reshape(B * G_cp, Dp)
    pd_all = cos_dist(all_p, all_p).reshape(B, G_cp, B, G_cp)     # [j, i, j', i']
    other_prompt = ~np.eye(B, dtype=bool)                          # j' != j
    if inter_mask is None:
        D_CP_inter = (pd_all * other_prompt[:, None, :, None]).sum(axis=(2, 3)) / ((B - 1) * G_cp)
    else:
        # GAP: owner minors rule (fallback only). Withheld prompts are left out of the "other prompts"; a prompt with
        # no other prompt left gets D_CP_inter = 0 (so reward 0 and no update from it this step).
        inter_mask = np.asarray(inter_mask, dtype=bool)
        if inter_mask.shape != (B,):
            raise ValueError(f"inter_mask must have shape ({B},), got {inter_mask.shape}")
        others = other_prompt & inter_mask[None, :]
        n_others = others.sum(axis=1) * G_cp                       # [B]
        total = (pd_all * others[:, None, :, None]).sum(axis=(2, 3))
        D_CP_inter = np.where(n_others[:, None] > 0, total / np.maximum(n_others, 1)[:, None], 0.0)

    # ---- Eq. reward: product of the six [0, 1] factors -----------------------------------
    reward = C * D_intra * D_inter * J_CP * D_CP_intra * D_CP_inter
    return {
        "reward": reward,
        "C": C,
        "D_intra": D_intra,
        "D_inter": D_inter,
        "J_CP": J_CP,
        "D_CP_intra": D_CP_intra,
        "D_CP_inter": D_CP_inter,
    }


# --------------------------------------------------------------------------------------
# Baselines: rewards for training the response model directly
# --------------------------------------------------------------------------------------

def dgrpo_rewards(resp_emb, rm_scores, ref_emb=None, use_deviation=False, T=-5.0, tau=1.0,
                  w_Q=1.0, w_D=1.0, w_Dev=1.0):
    """DGRPO reward per response (Eq. rm_reward, generalised by Eq. weighted_dgrpo_reward):

        r_i = Q_i^{w_Q} * D_i^{w_D} * [Dev_i^{w_Dev}]      (Dev only if use_deviation)

    resp_emb  [B, G, D]      response embeddings
    rm_scores [B, G]         raw RM scores
    ref_emb   [B, G_ref, D]  reference responses (needed if use_deviation)
    Q_i  = sigma((r_RM - T) / tau)                   (Eq. rm_quality, sigmoid variant)
    D_i  = mean_{i' != i} d(Y_i, Y_i')               (Eq. rm_diversity)
    Dev_i = mean over the reference set of d(Y_i, Y_ref)   (Eq. rm_deviation)
    The main DGRPO runs use w_Q = w_D = w_Dev = 1 (the weights only appear in the ablation).

    Returns a dict of [B, G] arrays: reward, Q, D, and Dev when use_deviation is True.
    """
    resp_emb = np.asarray(resp_emb, dtype=np.float64)
    rm_scores = np.asarray(rm_scores, dtype=np.float64)
    if resp_emb.ndim != 3:
        raise ValueError(f"resp_emb must be [B, G, D], got shape {resp_emb.shape}")
    B, G, D = resp_emb.shape
    if rm_scores.shape != (B, G):
        raise ValueError(f"rm_scores must be {(B, G)}, got {rm_scores.shape}")
    if not np.all(np.isfinite(rm_scores)):
        raise ValueError("rm_scores contains NaN or inf")
    if G < 2:
        raise ValueError(f"D_i needs G >= 2, got {G}")

    Q = sigmoid_gate(rm_scores, T, tau)                            # [B, G]
    dist = cos_dist(resp_emb, resp_emb)                            # [B, G, G]
    other = ~np.eye(G, dtype=bool)
    D_div = (dist * other).sum(axis=-1) / (G - 1)                  # [B, G]

    reward = Q ** w_Q * D_div ** w_D
    out = {"Q": Q, "D": D_div}
    if use_deviation:
        if ref_emb is None:
            raise ValueError("use_deviation=True needs ref_emb [B, G_ref, D]")
        ref_emb = np.asarray(ref_emb, dtype=np.float64)
        if ref_emb.ndim != 3 or ref_emb.shape[0] != B or ref_emb.shape[2] != D:
            raise ValueError(f"ref_emb must be [B={B}, G_ref, D={D}], got {ref_emb.shape}")
        Dev = deviation(resp_emb, ref_emb)                         # [B, G]
        reward = reward * Dev ** w_Dev
        out["Dev"] = Dev
    out["reward"] = reward
    return out


def darling_rewards(partition_labels, rm_scores, dev=None):
    """DARLING reward per response (Section 2.2.2, Eq. rm_quality raw variant):

        r_i = r_RM(X, Y_i) * D_i * [Dev_i],   D_i = (G - |partition(i)|) / (G - 1)

    partition_labels [B, G] ints  cluster ids from the equivalence classifier
    rm_scores        [B, G]       RAW reward-model scores (unbounded, not gated)
    dev              [B, G] or None  deviation per response, e.g. from deviation(); the paper trains
                                     DARLING both with and without this extra factor.

    Returns a dict of [B, G] arrays: reward, Q (the raw score), D, and Dev when dev is given.
    """
    labels = np.asarray(partition_labels)
    rm_scores = np.asarray(rm_scores, dtype=np.float64)
    if labels.ndim != 2:
        raise ValueError(f"partition_labels must be [B, G], got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"partition_labels must be integers, got dtype {labels.dtype}")
    if rm_scores.shape != labels.shape:
        raise ValueError(f"rm_scores must be {labels.shape}, got {rm_scores.shape}")
    if not np.all(np.isfinite(rm_scores)):
        raise ValueError("rm_scores contains NaN or inf")

    D_div = partition_diversity(labels)
    reward = rm_scores * D_div
    out = {"Q": rm_scores, "D": D_div}
    if dev is not None:
        dev = np.asarray(dev, dtype=np.float64)
        if dev.shape != labels.shape:
            raise ValueError(f"dev must be {labels.shape}, got {dev.shape}")
        reward = reward * dev
        out["Dev"] = dev
    out["reward"] = reward
    return out
