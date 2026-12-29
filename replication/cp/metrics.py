"""NoveltyBench evaluation metrics for the Creative Priming replication.

Paper: main.tex Section "Evaluation metrics" (lines ~432-460) and Appendix "Evaluation metrics"
(lines ~1138-1172). Everything here is per prompt, then averaged over prompts with `aggregate`.

Per prompt the inputs are:
  emb      [n, D]  embeddings of the method's responses (n = 64 in the paper)
  ref_emb  [m, D]  embeddings of the direct-generation reference responses (m = 64)
  quality  [n]     judge score per response, 0..100
  quality_threshold  mean judge score of the reference responses for this prompt
  labels   [n]     cluster labels from the NoveltyBench greedy partition (for distinct clusters)

Atomic metrics:   quality, deviation, diversity, Vendi score, distinct clusters.
Compound metrics: filtered Vendi / distinct (keep responses with quality > quality_threshold AND
                  deviation > 0.2), AUC-dev, AUC-qual and VUS (threshold sweeps, trapezoid rule).

All distances are the paper's d(a, b) = min(1, 1 - cos(a, b)) in [0, 1]. The paper's tables show diversity
and deviation x100 ("for presentation purposes only"); this module returns raw fractions (see TABLE_SCALE).

Units of the sweeps (worked out from Table 1 and the figure filtered_vendi_sweep_hausdorff_x100.pdf):
  * AUC-dev integrates over the deviation threshold in FRACTION units (0.00..1.00, dx = 0.01).
    The figure draws the CP (+dev) filtered-Vendi curve against deviation 0..60 (x100 drawing units):
    flat at ~5 up to ~15, then falling to 0 near ~50. Its area is ~5 * 0.2 + ~0.6 ~= 1.6 with x in
    fractions, but ~160 with x in 0..100 units. The legend says AUC 1.641, so x is in fractions.
  * AUC-qual integrates over the quality threshold in judge POINTS (0..100, dx = 1).
    At deviation > 0.2 the filtered Vendi stays near 5-6 for every quality threshold below the ~85-90 band
    where judge scores sit, then drops to 0 at 100: area ~5.5 * ~90 ~= 500 with x in points, ~5 with x in
    fractions. Table 1 reports 525.0, so x is in points.
  * VUS = deviation in fractions x quality in points: integrating AUC-dev (~1.6-1.9) over quality 0..100
    gives ~170-190; Table 1 reports 186.5. Cross-check: VUS / AUC-qual = 186.5 / 525.0 = 0.355 and
    AUC-dev / filtered Vendi = 1.641 / 4.70 = 0.349, the same ratio, as expected for a roughly separable
    surface. The distinct-cluster columns agree too (1003.2 / 2885.3 = 0.348; 7.85 / 22.8 = 0.344).
"""

import math

import numpy as np

# Default thresholds (paper Appendix "Filtered spread").
DEV_THRESHOLD = 0.2
# Sweep grids: "from 0 to 100 in increments of 1" (Figure caption). Deviation in fractions, quality in points.
DEV_SWEEP = np.arange(101) / 100.0          # 0.00, 0.01, ..., 1.00
QUAL_SWEEP = np.arange(101, dtype=float)    # 0, 1, ..., 100
DEV_STEP = 0.01
QUAL_STEP = 1.0

# Presentation scale used in the paper's tables (diversity and deviation shown out of 100).
TABLE_SCALE = {"diversity": 100.0, "deviation": 100.0}

# NoveltyBench distinct-cluster classifier (src/partition.py in github.com/novelty-bench/novelty-bench).
CLASSIFIER_MODEL = "yimingzhang/deberta-v3-large-generation-similarity"
CLASSIFIER_TOKENIZER = "microsoft/deberta-v3-large"  # NoveltyBench loads the tokenizer from the base model
CLASSIFIER_MAX_LEN = 128                             # per response, before [SEP]
CLASSIFIER_THRESHOLD = 0.102                         # "equivalent" iff P(class 1) > 0.102 (strict)


# ----------------------------------------------------------------------------------------------------------
# Distances
# ----------------------------------------------------------------------------------------------------------

def _unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D array of embeddings, got shape {x.shape}")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def cosine_distance(A, B):
    """d(a, b) = min(1, 1 - cos(a, b)) for every row pair. Returns [len(A), len(B)] in [0, 1].

    The lower clip at 0 and the snap of |d| < 1e-9 to 0 only remove float noise: 1 - cos(x, x) comes out as
    +-1e-16, and the strict "deviation > 0.00" test at the first sweep point must treat an exact copy of a
    reference response as deviation 0 (so the reference scored against itself gets 0, as in Table 1).
    """
    cos = _unit_rows(A) @ _unit_rows(B).T
    dist = np.clip(1.0 - cos, 0.0, 1.0)
    dist[dist < 1e-9] = 0.0
    return dist


def pairwise_distances(emb):
    """[n, n] matrix of d within one set, with an exact 0 diagonal (d(a, a) = 0)."""
    emb = np.asarray(emb, dtype=np.float64)
    if emb.shape[0] == 0:
        return np.zeros((0, 0))
    dist = cosine_distance(emb, emb)
    np.fill_diagonal(dist, 0.0)
    return dist


# ----------------------------------------------------------------------------------------------------------
# Atomic metrics
# ----------------------------------------------------------------------------------------------------------

def deviation(emb, ref_emb):
    """Per-response deviation [n]: distance to the CLOSEST reference response (eval uses min, not mean)."""
    ref_emb = np.asarray(ref_emb, dtype=np.float64)
    if ref_emb.shape[0] == 0:
        raise ValueError("deviation needs at least one reference response")
    return cosine_distance(emb, ref_emb).min(axis=1)


def diversity_from_distances(dist):
    """Mean pairwise distance over the n*(n-1)/2 unordered pairs (Eq. D_intra)."""
    n = dist.shape[0]
    if n < 2:
        return 0.0  # GAP: diversity of 0 or 1 responses is undefined in the paper; report 0
    iu = np.triu_indices(n, k=1)
    return float(dist[iu].mean())


def diversity(emb):
    """Mean pairwise cosine distance within a response set."""
    return diversity_from_distances(pairwise_distances(emb))


def vendi_from_distances(dist):
    """Vendi score = exp(Shannon entropy of the eigenvalues of K / n), K = 1 - d.

    Same computation as the reference vendi_score package (score_K): eigvalsh of K/n, keep eigenvalues > 0.
    Empty set -> 0 (task convention, so 0 survivors score 0). One item -> 1.
    """
    n = dist.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    K = 1.0 - dist
    eig = np.linalg.eigvalsh(K / n)
    # Clipping cos < 0 to distance 1 (K = 0) can make K slightly non-PSD; like the vendi package we drop
    # eigenvalues <= 0 (0 * log 0 = 0).
    eig = eig[eig > 0]
    return float(np.exp(-np.sum(eig * np.log(eig))))


def vendi_score(emb):
    """Vendi score of a set of embeddings: 1 if all identical, n if all mutually orthogonal."""
    return vendi_from_distances(pairwise_distances(emb))


def count_distinct(labels):
    """Number of clusters = number of distinct labels (ignores -1, which marks dropped responses)."""
    labels = np.asarray(labels)
    return int(len(set(labels[labels >= 0].tolist())))


# ----------------------------------------------------------------------------------------------------------
# Compound metrics: filter, then measure spread over survivors
# ----------------------------------------------------------------------------------------------------------

def creative_mask(quality, dev, quality_threshold, dev_threshold=DEV_THRESHOLD):
    """Responses that are individually creative: quality > threshold AND deviation > threshold (strict)."""
    quality = np.asarray(quality, dtype=np.float64)
    dev = np.asarray(dev, dtype=np.float64)
    return (quality > quality_threshold) & (dev > dev_threshold)


def filtered_vendi(dist, mask):
    """Vendi score of the surviving responses (0 survivors -> 0)."""
    idx = np.flatnonzero(mask)
    return vendi_from_distances(dist[np.ix_(idx, idx)])


def filtered_distinct(labels, mask, eq_matrix=None):
    """Distinct clusters among the survivors (0 survivors -> 0).

    Default: count the distinct labels of the full-set partition that still have a survivor.
    If eq_matrix is given, instead re-run the NoveltyBench greedy partition on the survivors only.
    # GAP: the paper says "measure ... distinct clusters over the surviving set" without saying whether the
    # partition is recomputed on the survivors. The two agree when the classifier is transitive; they can differ
    # when a cluster head is filtered out. Default (restrict) follows the task spec; repartition is available.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0
    if eq_matrix is not None:
        return count_distinct(partition_from_matrix(eq_matrix, keep=mask))
    return count_distinct(np.asarray(labels)[mask])


def _trapezoid(y, dx):
    """Trapezoid rule on an evenly spaced grid."""
    y = np.asarray(y, dtype=np.float64)
    if y.shape[0] < 2:
        return 0.0
    return float(dx * (y.sum() - 0.5 * (y[0] + y[-1])))


def sweep_metrics(dist, dev, quality, quality_threshold, labels=None, eq_matrix=None,
                  dev_threshold=DEV_THRESHOLD):
    """Filtered metrics at the default thresholds plus AUC-dev, AUC-qual and VUS for one prompt.

    dist [n, n] pairwise distances of the responses, dev [n] deviations, quality [n] judge scores.
    labels / eq_matrix: see filtered_distinct (distinct metrics are skipped if both are None).

    AUC-dev : quality fixed at quality_threshold (per-prompt reference mean), deviation threshold swept
              0.00..1.00 step 0.01, trapezoid with dx = 0.01 (fraction units).
    AUC-qual: deviation fixed at dev_threshold (0.2), quality threshold swept 0..100 step 1, dx = 1 (points).
              # GAP: the paper does not state the fixed deviation threshold for AUC-qual; 0.2 is its default.
    VUS     : both thresholds swept on the 101 x 101 grid (quality 0..100 absolute, not per-prompt),
              2-D trapezoid = trapezoid over deviation (dx = 0.01) then over quality (dx = 1).
    """
    dev = np.asarray(dev, dtype=np.float64)
    quality = np.asarray(quality, dtype=np.float64)
    do_distinct = labels is not None or eq_matrix is not None
    if eq_matrix is not None and labels is None:
        labels = partition_from_matrix(eq_matrix)

    cache = {}  # survivor mask bytes -> (vendi, distinct); many thresholds give the same survivor set

    def spread(mask):
        key = mask.tobytes()
        if key not in cache:
            v = filtered_vendi(dist, mask)
            c = filtered_distinct(labels, mask, eq_matrix) if do_distinct else float("nan")
            cache[key] = (v, c)
        return cache[key]

    dev_gt = dev[None, :] > DEV_SWEEP[:, None]        # [101, n]
    qual_gt = quality[None, :] > QUAL_SWEEP[:, None]  # [101, n]
    qual_default = quality > quality_threshold
    dev_default = dev > dev_threshold

    out = {}
    v, c = spread(qual_default & dev_default)
    out["filtered_vendi"] = v
    out["n_creative"] = int((qual_default & dev_default).sum())

    curve_dev = np.array([spread(dev_gt[i] & qual_default) for i in range(len(DEV_SWEEP))])    # [101, 2]
    curve_qual = np.array([spread(dev_default & qual_gt[j]) for j in range(len(QUAL_SWEEP))])  # [101, 2]
    grid = np.array([[spread(dev_gt[i] & qual_gt[j]) for j in range(len(QUAL_SWEEP))]
                     for i in range(len(DEV_SWEEP))])                                          # [101, 101, 2]

    out["auc_dev_vendi"] = _trapezoid(curve_dev[:, 0], DEV_STEP)
    out["auc_qual_vendi"] = _trapezoid(curve_qual[:, 0], QUAL_STEP)
    out["vus_vendi"] = _vus(grid[:, :, 0])
    if do_distinct:
        out["filtered_distinct"] = c
        out["auc_dev_distinct"] = _trapezoid(curve_dev[:, 1], DEV_STEP)
        out["auc_qual_distinct"] = _trapezoid(curve_qual[:, 1], QUAL_STEP)
        out["vus_distinct"] = _vus(grid[:, :, 1])
    return out


def _vus(surface):
    """Volume under a [dev, quality] surface: trapezoid over deviation for each quality, then over quality."""
    per_quality = [_trapezoid(surface[:, j], DEV_STEP) for j in range(surface.shape[1])]
    return _trapezoid(per_quality, QUAL_STEP)


def evaluate_prompt(emb, ref_emb, quality, quality_threshold, labels=None, eq_matrix=None,
                    dev_threshold=DEV_THRESHOLD, sweeps=True):
    """All atomic and compound metrics for one prompt (raw units; see module docstring).

    quality_threshold: the per-prompt threshold = mean judge score of the reference responses.
    labels: NoveltyBench partition of all n responses (distinct clusters). eq_matrix: optional pairwise
    equivalence matrix from `equivalence_matrix`; if given, filtered distinct re-partitions the survivors.
    """
    emb = np.asarray(emb, dtype=np.float64)
    quality = np.asarray(quality, dtype=np.float64)
    if quality.shape[0] != emb.shape[0]:
        raise ValueError("quality and emb must have the same number of responses")
    dist = pairwise_distances(emb)
    dev = deviation(emb, ref_emb)
    if eq_matrix is not None and labels is None:
        labels = partition_from_matrix(eq_matrix)

    out = {
        "quality": float(quality.mean()),
        "deviation": float(dev.mean()),
        "diversity": diversity_from_distances(dist),
        "vendi": vendi_from_distances(dist),
    }
    if labels is not None:
        out["distinct"] = count_distinct(labels)

    if sweeps:
        out.update(sweep_metrics(dist, dev, quality, quality_threshold, labels, eq_matrix, dev_threshold))
    else:
        mask = creative_mask(quality, dev, quality_threshold, dev_threshold)
        out["filtered_vendi"] = filtered_vendi(dist, mask)
        out["n_creative"] = int(mask.sum())
        if labels is not None:
            out["filtered_distinct"] = filtered_distinct(labels, mask, eq_matrix)
    return out


# ----------------------------------------------------------------------------------------------------------
# Aggregation over prompts
# ----------------------------------------------------------------------------------------------------------

def mean_ci(values):
    """Mean and 95% CI half-width over prompts: 1.96 * sd / sqrt(n_prompts) (normal approximation).

    # GAP: the paper does not say sample or population sd; we use the sample sd (ddof = 1).
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    if n == 0:
        return float("nan"), float("nan")
    mean = float(values.mean())
    if n < 2:
        return mean, float("nan")
    return mean, float(1.96 * values.std(ddof=1) / math.sqrt(n))


def aggregate(per_prompt):
    """Average a list of per-prompt metric dicts. Returns {name: {"mean", "ci95", "n"}}.

    Only metrics present in every prompt's dict are aggregated.
    """
    if not per_prompt:
        return {}
    keys = [k for k in per_prompt[0] if all(k in row for row in per_prompt)]
    out = {}
    for k in keys:
        mean, ci = mean_ci([row[k] for row in per_prompt])
        out[k] = {"mean": mean, "ci95": ci, "n": len(per_prompt)}
    return out


# ----------------------------------------------------------------------------------------------------------
# Distinct clusters: NoveltyBench greedy partition
# ----------------------------------------------------------------------------------------------------------
# Copied from github.com/novelty-bench/novelty-bench src/partition.py (equivalence_check_classifier,
# partition_responses / partition_pairwise, classifier_score):
#   * Responses are visited in order. Each response joins the FIRST existing class whose head (first member)
#     it is equivalent to; otherwise it starts a new class and becomes its head. The classifier is called as
#     scorer(head, candidate), head first.
#   * Equivalent iff P(class 1) > 0.102 (strict), after a cheap text shortcut (below).
#   * Classifier input: [CLS] head_tokens[:128] [SEP] cand_tokens[:128] [SEP], tokens from the
#     microsoft/deberta-v3-large tokenizer with add_special_tokens=False; token_type_ids are 0 up to and
#     including the first [SEP], 1 after. The prompt is passed in but ignored by the classifier.
#   * The cluster count is the number of classes. (The 2025 code stored `distinct = max(partition)`, i.e.
#     classes - 1; the 2026 code and this paper count classes.)
# Text shortcut, two versions of `maybe_test_equality`:
#   "unigram" (2025, commit 198b3264e6, the version behind NoveltyBench v1.0 and DARLING): if both responses
#       have <= 5 whitespace words (lowercased, stripped), equivalent iff 2 * |shared words| >= longer length,
#       and the classifier is not called.
#   "exact" (2026-09-10, commit f14b47c5a0 onward): only identical strings short-circuit to equivalent.
#   "none": always call the classifier.
# GAP: the paper does not say which NoveltyBench revision it used; default "unigram" (the long-standing
# v1.0 behaviour). Switch with shortcut="exact".

SHORTCUTS = ("unigram", "exact", "none")


def _shortcut(a, b, shortcut):
    """Return True/False if the text shortcut decides the pair, or None to defer to the classifier."""
    if shortcut == "unigram":
        ua = a.strip().lower().split()
        ub = b.strip().lower().split()
        max_len = max(len(ua), len(ub))
        if max_len <= 5:
            return len(set(ua) & set(ub)) * 2 >= max_len
        return None
    if shortcut == "exact":
        return True if a == b else None
    if shortcut == "none":
        return None
    raise ValueError(f"shortcut must be one of {SHORTCUTS}, got {shortcut!r}")


def is_equivalent(head, candidate, scorer, threshold=CLASSIFIER_THRESHOLD, shortcut="unigram"):
    """NoveltyBench equivalence check: text shortcut, else scorer(head, candidate) > threshold."""
    decided = _shortcut(head, candidate, shortcut)
    if decided is not None:
        return decided
    return scorer(head, candidate) > threshold


def partition_responses(texts, scorer, threshold=CLASSIFIER_THRESHOLD, shortcut="unigram"):
    """NoveltyBench greedy partition. scorer(a, b) -> probability that a and b are equivalent.

    Returns labels [n] numbered 0, 1, 2, ... in order of class creation. Calls the scorer lazily, exactly
    as NoveltyBench does (one call per (head, candidate) until the first match).
    """
    texts = list(texts)
    if not texts:
        raise ValueError("At least one response is required")  # same as NoveltyBench
    heads = []   # indices of class heads, in creation order
    labels = []
    for i, text in enumerate(texts):
        for c, h in enumerate(heads):
            if is_equivalent(texts[h], text, scorer, threshold, shortcut):
                labels.append(c)
                break
        else:
            labels.append(len(heads))
            heads.append(i)
    return labels


def equivalence_matrix(texts, scorer, threshold=CLASSIFIER_THRESHOLD, shortcut="unigram", batch_size=32):
    """Boolean [n, n] matrix with eq[i, j] (i < j) = is_equivalent(head=texts[i], candidate=texts[j]).

    The greedy partition only ever asks (earlier, later) pairs, so this upper triangle determines the partition
    of the full set and of ANY subset kept in the original order (see partition_from_matrix). Computing it once
    per prompt makes the 101 x 101 threshold sweeps cheap. If the scorer has a `many(pairs)` method (like
    DebertaSimilarityScorer) the undecided pairs are scored in batches.
    """
    texts = list(texts)
    n = len(texts)
    eq = np.zeros((n, n), dtype=bool)
    pending = []
    for i in range(n):
        for j in range(i + 1, n):
            decided = _shortcut(texts[i], texts[j], shortcut)
            if decided is None:
                pending.append((i, j))
            else:
                eq[i, j] = decided
    if pending:
        pairs = [(texts[i], texts[j]) for i, j in pending]
        many = getattr(scorer, "many", None)
        if many is not None:
            probs = many(pairs, batch_size=batch_size)
        else:
            probs = [scorer(a, b) for a, b in pairs]
        for (i, j), p in zip(pending, probs):
            eq[i, j] = p > threshold
    return eq


def partition_from_matrix(eq, keep=None):
    """Greedy NoveltyBench partition from a precomputed equivalence matrix.

    keep: optional boolean mask [n]; dropped responses get label -1 and the survivors are partitioned from
    scratch in their original order (identical to partition_responses on the kept texts).
    """
    eq = np.asarray(eq, dtype=bool)
    n = eq.shape[0]
    keep = np.ones(n, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    labels = np.full(n, -1, dtype=int)
    heads = []
    for i in np.flatnonzero(keep):
        for c, h in enumerate(heads):
            if eq[h, i]:
                labels[i] = c
                break
        else:
            labels[i] = len(heads)
            heads.append(i)
    return labels


def build_classifier_input(tokenizer, a, b, max_len=CLASSIFIER_MAX_LEN):
    """NoveltyBench classifier input for one pair: ([CLS] a [SEP] b [SEP] ids, token_type_ids)."""
    input_ids = [tokenizer.cls_token_id]
    for s in (a, b):
        input_ids.extend(tokenizer.encode(s, truncation=True, max_length=max_len, add_special_tokens=False))
        input_ids.append(tokenizer.sep_token_id)
    first_len = input_ids.index(tokenizer.sep_token_id) + 1
    token_type_ids = [0] * first_len + [1] * (len(input_ids) - first_len)
    return input_ids, token_type_ids


class DebertaSimilarityScorer:
    """yimingzhang/deberta-v3-large-generation-similarity, formatted exactly as NoveltyBench does.

    scorer(a, b) -> P(equivalent) for one pair (no padding, as in NoveltyBench's partition.py).
    scorer.many(pairs, batch_size) -> list of probabilities, right-padded with an attention mask
    (as in NoveltyBench's classifier evaluation code, DataCollatorWithPadding).
    """

    def __init__(self, model_name=CLASSIFIER_MODEL, tokenizer_name=CLASSIFIER_TOKENIZER, device=None,
                 max_len=CLASSIFIER_MAX_LEN):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.torch = torch
        self.device = device
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        # fp32 as in NoveltyBench's partition.py (no dtype argument there).
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()

    def __call__(self, a, b):
        torch = self.torch
        ids, tts = build_classifier_input(self.tokenizer, a, b, self.max_len)
        with torch.inference_mode():
            logits = self.model(
                input_ids=torch.tensor([ids], device=self.device, dtype=torch.int64),
                token_type_ids=torch.tensor([tts], device=self.device, dtype=torch.int64),
            ).logits
        return float(logits.float().softmax(-1)[0, 1].cpu())

    def many(self, pairs, batch_size=32):
        torch = self.torch
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        probs = []
        for start in range(0, len(pairs), batch_size):
            feats = [build_classifier_input(self.tokenizer, a, b, self.max_len)
                     for a, b in pairs[start:start + batch_size]]
            width = max(len(ids) for ids, _ in feats)
            ids = [x + [pad_id] * (width - len(x)) for x, _ in feats]
            tts = [t + [0] * (width - len(t)) for _, t in feats]
            att = [[1] * len(x) + [0] * (width - len(x)) for x, _ in feats]
            with torch.inference_mode():
                logits = self.model(
                    input_ids=torch.tensor(ids, device=self.device, dtype=torch.int64),
                    token_type_ids=torch.tensor(tts, device=self.device, dtype=torch.int64),
                    attention_mask=torch.tensor(att, device=self.device, dtype=torch.int64),
                ).logits
            probs.extend(logits.float().softmax(-1)[:, 1].cpu().tolist())
        return probs


def load_similarity_scorer(device=None):
    """Load the NoveltyBench distinct-cluster classifier (downloads ~1.7 GB on first use)."""
    return DebertaSimilarityScorer(device=device)
