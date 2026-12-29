"""Rewards for the two baselines, DGRPO and DARLING, as TRL GRPOTrainer reward functions.

Paper (paper/source/main.tex): Section 2.2.2 "Diversity-Enhancing Baselines" (lines ~222-236), the experimental
setup (lines ~397, 414-424) and Appendix "Diversified GRPO (DGRPO)" (Algorithm rm_diversity, lines ~1000-1080).
DARLING: Li et al. 2025, arXiv 2509.02534, and its code (gaps/sources/darling_repo_*).

In both baselines the policy is the RESPONSE model itself. For each prompt X it samples G responses from the plain
prompt (no primer, no template), each response gets one scalar reward, and the group of G gives the advantage:

  DGRPO    r_i = Q_i * D_i * [Dev_i]                       (Eq. rm_reward; cp.rewards.dgrpo_rewards)
           Q_i  = sigmoid((r_RM(X, Y_i) - T) / tau)        (Eq. rm_quality, sigmoid variant)
           D_i  = mean distance of Y_i to its G - 1 siblings (Eq. rm_diversity, embedding distance)
           Dev_i = mean distance of Y_i to the G_ref cached reference responses (Eq. rm_deviation, optional)
           A = (r - mean) / sqrt(var + delta), population variance (Algorithm rm_diversity)
  DARLING  r_i = r_RM(X, Y_i) * max(D_i, 0.1) * [Dev_i]   (Eq. rm_quality raw variant; cp.rewards.darling_rewards)
           D_i = (G - |partition(i)|) / (G - 1); partitions from a learned pairwise equivalence classifier
           A = r - mean (no std normalisation; DARLING's norm_adv_by_std_in_grpo False)

The distance is the paper's d(a, b) = min(1, 1 - cos(phi(a), phi(b))) with phi = Qwen3-Embedding-0.6B, the same
embedder, reward model and reference store as Creative Priming (cp.cp_reward).

The DARLING partition (GAP: G18, decided in gaps/GAPS.md; code in gaps/sources/darling_repo_partition_reward_
modernbert.py):
  * classifier: dogtooth/similarity-classifier-f168-hf (ModernBERT-base fine-tuned for "same idea?"), named in the
    paper (line 397). Not the NoveltyBench deberta classifier, which is the EVAL cluster counter (cp.metrics).
  * input: [CLS] tokens(a)[:1022] [SEP] tokens(b)[:1022] [SEP] (DARLING's MAX_LEN 2048, split in half),
    P(similar) = softmax(logits)[-1], "similar" if P > 0.32 (strict);
  * a cheap text shortcut first: if both responses have at most 5 words, they are the same iff they share at least
    half of the longer one's words (DARLING's maybe_test_equality, the same code as cp.metrics "unigram");
  * ALL G(G-1)/2 pairs are checked and joined with union-find (not NoveltyBench's greedy "first head" rule), so
    a ~ b and b ~ c puts a, b and c in one partition even if a !~ c;
  * diversity floor max(D_i, 0.1), as in DARLING's partition() ("if zero reward to 0.1").

Masked prompts. A prompt whose id is on the discard list (owner rule R4, or flagged by the minors check) is never
sent to the reward model, the embedder or the classifier, and all its responses get advantage 0, like a
zero-variance group. A prompt withheld by the minors check (no substitute left; cp.minors_check) is also on the
discard list, so the same applies; its responses were written for a placeholder text, never for the real prompt.

Memory (owner measurement 2026-12-22, this Mac): the torch MPS cache is released before the reward model loads
(the policy's generation pass leaves its KV cache in the pool), and the reward model is loaded only to score and
then freed (cp.cp_reward.UnloadingScorer, rm_unload in the configs).
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from cp.cp_reward import (
    _broadcast_object_list,
    _gather_object,
    _stats,
    completion_text,
    device_memory_gb,
    masked_group_advantages,
    release_device_memory,
)
from cp.discard import load_discard_ids
from cp.metrics import equivalence_matrix
from cp.rewards import darling_rewards, deviation, dgrpo_rewards
from cp.templates import direct_messages

METHODS = ("dgrpo", "darling")
ADVANTAGES = ("paper", "center", "raw")

# DARLING partition classifier (paper line 397; DARLING repo partition_reward_vllm_serve_modernbert.py).
DARLING_CLASSIFIER = "dogtooth/similarity-classifier-f168-hf"
# DARLING's code loads the tokenizer of the base model (answerdotai/ModernBERT-base). Checked 2026-12-23: its
# vocabulary and its encodings are identical to the tokenizer shipped in the classifier repo.
DARLING_TOKENIZER = "answerdotai/ModernBERT-base"
DARLING_THRESHOLD = 0.32  # "similar" iff P(similar) > 0.32 (strict), DARLING's THRESHOLD
DARLING_MAX_TOKENS = 1022  # tokens per response: (MAX_LEN 2048 - 3) // 2 in DARLING's build_input_ids
DARLING_FLOOR = 0.1  # DARLING: rewards = [max(r, 0.1) for r in rewards]
DARLING_SHORTCUT = "unigram"  # DARLING's maybe_test_equality (cp.metrics._shortcut "unigram" is the same code)


# --------------------------------------------------------------------------------------
# DARLING partition: all pairs, union-find
# --------------------------------------------------------------------------------------

def union_find_labels(eq):
    """Partition labels [n] from a pairwise "same" matrix: eq[i, j] (i < j) True joins i and j (DARLING's
    process_uid_partition). Labels are 0, 1, 2, ... in order of each partition's first member."""
    eq = np.asarray(eq, dtype=bool)
    n = eq.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if eq[i, j]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    labels, names = [], {}
    for k in range(n):
        root = find(k)
        if root not in names:
            names[root] = len(names)
        labels.append(names[root])
    return np.asarray(labels, dtype=np.int64)


class _CountingScorer:
    """Wraps a pair scorer and counts the pairs it was asked about (the shortcut decides the others)."""

    def __init__(self, scorer):
        self.scorer = scorer
        self.n_pairs = 0

    def __call__(self, a, b):
        self.n_pairs += 1
        return self.scorer(a, b)

    def many(self, pairs, batch_size=8):
        self.n_pairs += len(pairs)
        many = getattr(self.scorer, "many", None)
        if many is not None:
            return many(pairs, batch_size=batch_size)
        return [self.scorer(a, b) for a, b in pairs]


def darling_partition(texts, scorer, threshold=DARLING_THRESHOLD, shortcut=DARLING_SHORTCUT, batch_size=8):
    """DARLING's semantic partition of one group of responses: (labels [n], number of pairs sent to the scorer).

    scorer(a, b) -> P(similar), or an object with many(pairs, batch_size) (ModernBertPairScorer). Pairs are asked
    head first, (texts[i], texts[j]) with i < j, as DARLING does. Uses cp.metrics.equivalence_matrix (shortcut and
    strict threshold) for the pairwise decisions, then union-find over every "same" pair."""
    counting = _CountingScorer(scorer)
    eq = equivalence_matrix(list(texts), counting, threshold=threshold, shortcut=shortcut, batch_size=batch_size)
    return union_find_labels(eq), counting.n_pairs


def darling_parts(partition_labels, rm_scores, dev=None, floor=DARLING_FLOOR):
    """DARLING reward per response with the diversity floor: r_i = r_RM_i * max(D_i, floor) * [Dev_i].

    partition_labels [B, G] ints, rm_scores [B, G] RAW reward-model scores (negatives kept, G20i), dev [B, G] or
    None. Built on cp.rewards.darling_rewards (which checks the inputs and gives Q, the floor-free D and Dev); with
    floor 0 the reward is exactly darling_rewards' reward.
    Returns a dict of [B, G] arrays: reward, Q (raw score), D (floored), D_raw, and Dev when dev is given.
    """
    base = darling_rewards(partition_labels, rm_scores, dev=dev)
    D = np.maximum(base["D"], float(floor))
    reward = base["Q"] * D
    out = {"Q": base["Q"], "D": D, "D_raw": base["D"]}
    if dev is not None:
        reward = reward * base["Dev"]
        out["Dev"] = base["Dev"]
    out["reward"] = reward
    return out


def centered_advantages(r, valid):
    """A = r - mean over the valid members of each row (no std normalisation; DARLING). Invalid members get 0, and a
    row with no valid member is all 0."""
    r = np.asarray(r, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    out = np.zeros_like(r)
    for j in range(r.shape[0]):
        v = valid[j]
        if v.any():
            out[j, v] = r[j, v] - r[j, v].mean()
    return out


# --------------------------------------------------------------------------------------
# The DARLING classifier (dogtooth/similarity-classifier-f168-hf, ModernBERT)
# --------------------------------------------------------------------------------------

def build_pair_input(tokenizer, a, b, max_tokens=DARLING_MAX_TOKENS):
    """Classifier input ids for one pair: [CLS] tokens(a)[:max_tokens] [SEP] tokens(b)[:max_tokens] [SEP].

    # GAP: G18 ("1,022 tokens per response"). This is the token path of DARLING's build_input_ids (tokenize=True).
    # Its served path (tokenize=False) instead cut each response to 1,022 WHITESPACE words and sent the text with
    # "[CLS]" / "[SEP]" written into it to a vLLM /classify endpoint, which may add its own special tokens around
    # it. Our responses are at most 1,024 Qwen tokens, so the cut almost never matters; we keep the clean format
    # the classifier was fine-tuned on (one [CLS], [SEP] between and after the two texts)."""
    ids = [tokenizer.cls_token_id]
    for text in (a, b):
        ids.extend(tokenizer.encode(text, truncation=True, max_length=int(max_tokens), add_special_tokens=False))
        ids.append(tokenizer.sep_token_id)
    return ids


class ModernBertPairScorer:
    """P(similar) for pairs of responses from DARLING's ModernBERT classifier.

    scorer(a, b) -> one probability; scorer.many(pairs, batch_size) -> a list, batched with right padding and an
    attention mask (pairs sorted by length to limit padding, results in the input order).
    # GAP: fp32 (the checkpoint's own dtype; DARLING served it with vLLM, precision not stated). Device: cuda, then
    # mps, then cpu. It stays loaded for the whole run (about 0.6 GB); its cache is freed after each step's use.
    """

    def __init__(self, model_name=DARLING_CLASSIFIER, tokenizer_name=DARLING_TOKENIZER, device=None,
                 max_tokens=DARLING_MAX_TOKENS, dtype="float32", batch_size=8):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from cp.clients import default_device

        self.torch = torch
        self.device = device or default_device()
        self.max_tokens = int(max_tokens)
        self.batch_size = int(batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=getattr(torch, dtype))
        self.model.to(self.device).eval()
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    def _probs(self, batch_ids):
        torch = self.torch
        width = max(len(x) for x in batch_ids)
        ids = [x + [self.pad_id] * (width - len(x)) for x in batch_ids]
        att = [[1] * len(x) + [0] * (width - len(x)) for x in batch_ids]
        with torch.inference_mode():
            logits = self.model(input_ids=torch.tensor(ids, device=self.device, dtype=torch.int64),
                                attention_mask=torch.tensor(att, device=self.device, dtype=torch.int64)).logits
        return logits.float().softmax(-1)[:, -1].cpu().tolist()  # DARLING: prob[-1] is P(similar)

    def __call__(self, a, b):
        return self._probs([build_pair_input(self.tokenizer, a, b, self.max_tokens)])[0]

    def many(self, pairs, batch_size=None):
        batch_size = int(batch_size or self.batch_size)
        feats = [build_pair_input(self.tokenizer, a, b, self.max_tokens) for a, b in pairs]
        order = sorted(range(len(feats)), key=lambda i: len(feats[i]), reverse=True)
        probs = [0.0] * len(feats)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            for i, p in zip(idx, self._probs([feats[i] for i in idx])):
                probs[i] = float(p)
        return probs


# --------------------------------------------------------------------------------------
# The reward function
# --------------------------------------------------------------------------------------

@dataclass
class BaselineRewardConfig:
    method: str = "dgrpo"  # "dgrpo" or "darling"
    g: int = 8  # responses per prompt (must equal GRPOConfig.num_generations)
    T: float = -5.0  # DGRPO quality gate threshold on the raw RM score
    tau: float = 1.0  # DGRPO quality gate temperature
    use_deviation: bool = False  # the paper trains both baselines with and without the deviation factor
    # DGRPO factor weights (Eq. weighted_dgrpo_reward); the paper's main runs use 1, 1, 1.
    w_Q: float = 1.0
    w_D: float = 1.0
    w_Dev: float = 1.0
    # "paper": (r - mean) / sqrt(var + delta) (DGRPO, Algorithm rm_diversity); "center": r - mean (DARLING);
    # both are returned to TRL, which runs with scale_rewards="none". "raw": the raw reward, TRL normalises it.
    advantage: str = "paper"
    delta: float = 1e-12  # GAP: G3 (same as Creative Priming)
    diversity_floor: float = DARLING_FLOOR  # DARLING only
    partition_threshold: float = DARLING_THRESHOLD  # DARLING only
    partition_shortcut: str = DARLING_SHORTCUT  # DARLING only
    partition_batch_size: int = 8  # DARLING only: pairs per classifier forward pass
    resp_max_tokens: int = 1024  # only used to count responses cut at the length limit
    rollout_every: int = 10  # save full rollouts every k reward calls (0 = never)
    rollout_prompts: int = 4


class BaselineReward:
    """TRL reward function for DGRPO / DARLING: reward_fn(prompts, completions, original_prompt, prompt_id, ...)
    -> list[float], one value per response in TRL's order (the G responses of a prompt are consecutive).

    rm_scorer     object with .score(prompts, responses) -> raw RM scores (cp.clients.RewardModelScorer, usually
                  inside cp.cp_reward.UnloadingScorer and cp.clients.CachedScorer).
    embedder      object with .encode(texts) -> [n, D] unit rows (Qwen3-Embedding-0.6B). Needed by DGRPO and by
                  any run with use_deviation; None otherwise.
    references    cp.cp_reward.ReferenceStore (use_deviation only): the G_ref cached responses of the initial model.
    pair_scorer   DARLING's classifier (ModernBertPairScorer or anything with the same call / many()).
    config        BaselineRewardConfig.
    log_path, rollout_path   reward_log.jsonl (one line per call: every factor's statistics, timings, per-prompt
                  values) and rollouts.jsonl (full responses every rollout_every calls).
    discard_path  the discard file (cp.discard): listed prompts are never scored and get advantage 0.
    cost_meter    the training grader's cp.clients.UsageMeter (the minors check is its only use in the baselines),
                  so each step's grader cost is logged. None: no cost fields.

    The dataset needs the columns "original_prompt" and "prompt_id". With several processes only the main process
    needs the scorers (the others pass None and take part in the gather and the broadcast, as in cp.cp_reward).
    """

    def __init__(self, rm_scorer, embedder=None, references=None, pair_scorer=None, config=None, log_path=None,
                 rollout_path=None, discard_path=None, cost_meter=None):
        self.config = config or BaselineRewardConfig()
        cfg = self.config
        if cfg.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {cfg.method!r}")
        if cfg.advantage not in ADVANTAGES:
            raise ValueError(f"advantage must be one of {ADVANTAGES}, got {cfg.advantage!r}")
        if cfg.g < 2:
            raise ValueError(f"the diversity terms need g >= 2 responses per prompt, got {cfg.g}")
        self.__name__ = cfg.method  # TRL names the reward in its logs from this
        self.rm_scorer = rm_scorer
        self.embedder = embedder
        self.references = references
        self.pair_scorer = pair_scorer
        self.log_path = Path(log_path) if log_path else None
        self.rollout_path = Path(rollout_path) if rollout_path else None
        self.discard_path = Path(discard_path) if discard_path else None
        self.discarded = load_discard_ids(self.discard_path) if self.discard_path else set()
        self.cost_meter = cost_meter
        self._cost_mark = cost_meter.snapshot() if cost_meter is not None else None
        self.accelerator = None  # set by train_baseline.py after the trainer exists (multi-process gather)
        self.release_memory = True  # give the torch GPU cache back before the RM and after the scorers
        self.n_calls = 0
        self.n_refused_total = 0  # kept for the shared minors-check code; the baselines have no primer judge
        self._ref_emb_cache = {}
        # Fields that other parts of the step add to this step's reward_log line: the minors check
        # (cp.minors_check.MinorsGuard) and the generation chunks (scripts/train_baseline.py). Cleared when logged.
        self.step_extras = {}

    def components(self):
        names = ["reward", "Q", "D"] + (["D_raw"] if self.config.method == "darling" else [])
        return names + (["Dev"] if self.config.use_deviation else [])

    def reset_cost_mark(self):
        """Start the next step's cost window now (after the start-up minors check of the probe prompts)."""
        self._cost_mark = self.cost_meter.snapshot() if self.cost_meter is not None else None

    def _cost_fields(self):
        if self.cost_meter is None:
            return {"judge_cost_usd_step": None, "judge_cost_usd_total": None, "judge_providers": None}
        now = self.cost_meter.snapshot()
        d = type(self.cost_meter).delta(now, self._cost_mark)
        self._cost_mark = now
        return {"judge_cost_usd_step": round(d["cost_usd"], 8), "judge_cost_usd_total": round(now["cost_usd"], 8),
                "judge_providers": d["providers"]}

    # ---- TRL entry point ---------------------------------------------------------------

    def __call__(self, prompts, completions, original_prompt=None, prompt_id=None, trainer_state=None,
                 log_metric=None, completion_ids=None, primer_input_tokens=None, **kwargs):
        if original_prompt is None or prompt_id is None:
            raise ValueError("the training dataset needs 'original_prompt' and 'prompt_id' columns")
        responses = [completion_text(c) for c in completions]
        if self.release_memory:
            # The policy's generation pass leaves its KV cache in PyTorch's MPS pool (seen live 2026-12-22 in the CP
            # run); give it back before the reward model loads.
            release_device_memory()
        step = int(trainer_state.global_step) if trainer_state is not None else self.n_calls
        n = len(responses)
        tokens = [len(x) for x in completion_ids] if completion_ids is not None else [None] * n
        prompt_tokens = list(primer_input_tokens) if primer_input_tokens is not None else [None] * n
        local = [(str(pid), x, r, {"tokens": t, "prompt_tokens": pt})
                 for pid, x, r, t, pt in zip(prompt_id, original_prompt, responses, tokens, prompt_tokens)]

        acc = self.accelerator
        if acc is None or acc.num_processes == 1:
            values, summary = self._score_flat(local, step)
        else:
            everything = _gather_object(local)  # all processes' tuples, in process order
            payload = [None]
            if acc.is_main_process:
                payload = [self._score_flat(everything, step)]
            payload = _broadcast_object_list(payload)
            all_values, summary = payload[0]
            start = acc.process_index * len(local)
            values = all_values[start:start + len(local)]

        if log_metric is not None and summary is not None:
            m = self.config.method
            for name in self.components():
                log_metric(f"{m}/{name}", summary[name]["mean"])
            log_metric(f"{m}/rm_score", summary["rm_score"]["mean"])
            log_metric(f"{m}/zeroed_prompts", summary["n_zeroed_prompts"])
            log_metric(f"{m}/frac_zero_variance_groups", summary["frac_zero_variance_groups"])
        return values

    def _score_flat(self, tuples, step):
        g = self.config.g
        if len(tuples) % g != 0:
            raise ValueError(f"batch of {len(tuples)} responses is not a multiple of g={g}")
        B = len(tuples) // g
        ids, originals, responses, extras = [], [], [], []
        for j in range(B):
            block = tuples[j * g:(j + 1) * g]
            if len({t[0] for t in block}) != 1:
                raise ValueError(f"responses {j * g}..{(j + 1) * g - 1} do not share one prompt id: TRL's order is "
                                 "not g consecutive responses per prompt (check num_generations == g)")
            ids.append(block[0][0])
            originals.append(block[0][1])
            responses.append([t[2] for t in block])
            extras.append([t[3] if len(t) > 3 else {} for t in block])
        out = self.score_batch(ids, originals, responses, step=step, extras=extras)
        key = "reward" if self.config.advantage == "raw" else "advantage"
        return out[key].ravel().tolist(), out["summary"]

    # ---- scoring -----------------------------------------------------------------------

    def score_batch(self, ids, originals, responses, step=0, extras=None, log=True):
        """Score B prompts x g responses. responses: B lists of g texts (thinking already stripped).

        log False scores without writing reward_log / rollouts or counting the call (probe passes).
        Returns every factor as a [B, g] array, "advantage" [B, g] (what TRL trains on), "rm_scores" [B, g],
        "labels" [B, g] (DARLING partitions; arange for DGRPO), "zeroed" [B] and a "summary" dict (also logged).
        """
        cfg = self.config
        B, G = len(ids), cfg.g
        ids = [str(x) for x in ids]
        if any(len(r) != G for r in responses):
            raise ValueError(f"each prompt needs exactly g={G} responses")
        if cfg.use_deviation and self.references is None:
            raise ValueError("use_deviation=True needs a ReferenceStore")
        need_emb = cfg.method == "dgrpo" or cfg.use_deviation
        if need_emb and self.embedder is None:
            raise ValueError(f"{cfg.method} with use_deviation={cfg.use_deviation} needs an embedder")
        if cfg.method == "darling" and self.pair_scorer is None:
            raise ValueError("darling needs a pair_scorer (the partition classifier)")
        skipped = np.array([pid in self.discarded for pid in ids], dtype=bool)
        minors_now = (self.step_extras.get("minors_check") or {}) if log else {}
        withheld_ids = {str(x) for x in (minors_now.get("unreplaced_ids") or [])}
        withheld = np.array([pid in withheld_ids for pid in ids], dtype=bool)
        zeroed = skipped | withheld  # withheld ids are on the discard list too; "|" only guards against a race
        active = [j for j in range(B) if not zeroed[j]]
        timings = {}
        t_start = time.time()

        # 1. Reference responses (deviation only): cached in the reference file, generated on demand by the response
        # server (the initial model) for prompts that have none yet.
        active_refs = None
        t = time.time()
        if cfg.use_deviation and active:
            active_refs = self.references.get_many([ids[j] for j in active], [originals[j] for j in active])
        timings["references_s"] = time.time() - t

        # 2. Reward model on the original prompt (the policy's input is the plain prompt anyway).
        t = time.time()
        if self.release_memory:
            release_device_memory()
        q = np.zeros((B, G), dtype=np.float64)
        rm_prompts = [originals[j] for j in active for _ in range(G)]
        rm_responses = [r for j in active for r in responses[j]]
        if rm_responses:
            scores = np.asarray(self.rm_scorer.score(rm_prompts, rm_responses), dtype=np.float64)
            q[active] = scores.reshape(len(active), G)
        timings["reward_model_s"] = time.time() - t

        # 3. Embeddings (DGRPO diversity, deviation). Masked prompts keep zero rows (never used: advantage 0).
        t = time.time()
        resp_emb = ref_emb = None
        if need_emb:
            emb = self.embedder.encode(rm_responses) if rm_responses else None
            dim = emb.shape[1] if emb is not None else int(getattr(self.embedder, "dim", 1))
            resp_emb = np.zeros((B, G, dim), dtype=np.float32)
            if emb is not None:
                resp_emb[active] = emb.reshape(len(active), G, dim)
            if cfg.use_deviation:
                todo = [(ids[j], r) for j, r in zip(active, active_refs or []) if ids[j] not in self._ref_emb_cache]
                if todo:
                    flat = [x for _, r in todo for x in r]
                    e = self.embedder.encode(flat)
                    pos = 0
                    for pid, r in todo:
                        self._ref_emb_cache[pid] = e[pos:pos + len(r)]
                        pos += len(r)
                sizes = {len(self._ref_emb_cache[ids[j]]) for j in active}
                if len(sizes) > 1:
                    raise ValueError(f"reference sets have different sizes {sizes}")
                n_ref = sizes.pop() if sizes else G
                ref_emb = np.zeros((B, n_ref, dim), dtype=np.float32)
                for j in active:
                    ref_emb[j] = self._ref_emb_cache[ids[j]]
        timings["embed_s"] = time.time() - t

        # 4. DARLING partitions (all pairs, union-find), active prompts only.
        t = time.time()
        labels = np.tile(np.arange(G, dtype=np.int64), (B, 1))
        n_pairs_scored = 0
        if cfg.method == "darling":
            for j in active:
                labels[j], n_scored = darling_partition(responses[j], self.pair_scorer, cfg.partition_threshold,
                                                        cfg.partition_shortcut, cfg.partition_batch_size)
                n_pairs_scored += n_scored
        timings["partition_s"] = time.time() - t
        gpu_gb = device_memory_gb()
        if self.release_memory:
            release_device_memory()

        # 5. Reward and advantage.
        if cfg.method == "dgrpo":
            parts = dgrpo_rewards(resp_emb, q, ref_emb=ref_emb, use_deviation=cfg.use_deviation, T=cfg.T,
                                  tau=cfg.tau, w_Q=cfg.w_Q, w_D=cfg.w_D, w_Dev=cfg.w_Dev)
        else:
            dev = deviation(resp_emb, ref_emb) if cfg.use_deviation else None
            parts = darling_parts(labels, q, dev=dev, floor=cfg.diversity_floor)
        parts = {k: np.asarray(v, dtype=np.float64) for k, v in parts.items()}
        valid = np.repeat(~zeroed[:, None], G, axis=1)
        if cfg.advantage == "paper":
            advantage = masked_group_advantages(parts["reward"], valid, delta=cfg.delta)
        elif cfg.advantage == "center":
            advantage = centered_advantages(parts["reward"], valid)
        else:
            advantage = np.zeros((B, G))  # TRL computes it; logged as 0 here
        # Masked prompts: every factor is 0 (nothing was scored for them; a constant reward gives A = 0 in raw mode).
        parts = {k: np.where(valid, v, 0.0) for k, v in parts.items()}
        timings["total_s"] = time.time() - t_start

        summary = self._summary(step, ids, responses, parts, q, labels, advantage, zeroed, skipped, withheld,
                                extras, n_pairs_scored, gpu_gb, timings)
        if log:
            summary.update(self._cost_fields())
            extras_now, self.step_extras = self.step_extras, {}
            minors = extras_now.pop("minors_check", None)
            summary["n_minors_checked"] = minors["checked"] if minors else None
            summary["n_minors_flagged"] = minors["flagged"] if minors else None
            if minors:
                summary["minors_check"] = minors
            summary.update(extras_now)
            self._log(summary)
            if cfg.rollout_every and self.rollout_path and self.n_calls % cfg.rollout_every == 0:
                self._save_rollout(step, ids, originals, responses, q, parts, advantage, labels, skip=zeroed)
            self.n_calls += 1
        return {**parts, "advantage": advantage, "rm_scores": q, "labels": labels, "zeroed": zeroed,
                "withheld": withheld, "summary": summary}

    def _summary(self, step, ids, responses, parts, q, labels, advantage, zeroed, skipped, withheld, extras,
                 n_pairs_scored, gpu_gb, timings):
        cfg = self.config
        B, G = len(ids), cfg.g
        keep = ~zeroed
        q_keep = q[keep] if keep.any() else q
        group_std = parts["reward"].std(axis=1)
        kept_std = group_std[keep]
        flat = [r for j in range(B) if keep[j] for r in responses[j]]
        toks = [e.get("tokens") for j, row in enumerate(extras or []) if keep[j] for e in row]
        toks = [t for t in toks if t is not None]
        ptoks = [e.get("prompt_tokens") for row in (extras or []) for e in row[:1]]
        ptoks = [t for t in ptoks if t is not None]
        summary = {name: _stats(parts[name][keep] if keep.any() else parts[name]) for name in self.components()}
        summary.update({
            "step": step,
            "call": self.n_calls,
            "method": cfg.method,
            "use_deviation": bool(cfg.use_deviation),
            "advantage_mode": cfg.advantage,
            "n_prompts": B,
            "n_responses": B * G,
            "n_scored_responses": len(flat),
            "rm_score": _stats(q_keep),
            "frac_rm_above_T": float((q_keep > cfg.T).mean()),
            # GAP: G20i. DARLING multiplies negative raw scores by diversity, which then rewards LOW diversity.
            "frac_rm_negative": float((q_keep < 0).mean()),
            "advantage": _stats(advantage),
            "reward_group_std": float(kept_std.mean()) if kept_std.size else 0.0,
            # GAP: G20l. "Zero variance" = a group std below 1e-12, counted over the groups that train this step.
            "frac_zero_variance_groups": float((kept_std < 1e-12).mean()) if kept_std.size else 0.0,
            "frac_groups_std_below_1e-6": float((kept_std < 1e-6).mean()) if kept_std.size else 0.0,
            "n_zeroed_prompts": int(zeroed.sum()),
            "n_skipped_discarded": int(skipped.sum()),
            "n_withheld": int(withheld.sum()),
            "response_chars": float(np.mean([len(r) for r in flat])) if flat else 0.0,
            "empty_responses": int(sum(len(r.strip()) == 0 for r in flat)),
            "response_tokens": {"mean": float(np.mean(toks)), "max": int(max(toks))} if toks else None,
            # Responses that used the whole token budget (cut at the limit, or ended exactly there).
            "frac_responses_at_max_tokens": float(np.mean([t >= cfg.resp_max_tokens for t in toks])) if toks else None,
            "prompt_tokens": {"mean": float(np.mean(ptoks)), "max": int(max(ptoks))} if ptoks else None,
            "torch_gpu_gb": gpu_gb,
            "timings": timings,
        })
        if cfg.method == "darling":
            kept = [j for j in range(B) if keep[j]]
            n_parts = [len(np.unique(labels[j])) for j in kept]
            singleton = [np.bincount(labels[j])[labels[j]] == 1 for j in kept]  # [g] bools per kept group
            summary["partitions_per_group"] = float(np.mean(n_parts)) if kept else None
            summary["frac_singleton_responses"] = float(np.mean(singleton)) if kept else None
            summary["frac_floor_applied"] = float((parts["D_raw"][keep] < cfg.diversity_floor).mean()) \
                if kept else None
            summary["classifier_pairs"] = int(n_pairs_scored)  # pairs the classifier scored
            summary["shortcut_pairs"] = int(len(kept) * G * (G - 1) // 2 - n_pairs_scored)  # decided by the text rule
        values = {name: np.round(parts[name], 6).tolist() for name in self.components()}
        values.update({"rm": np.round(q, 6).tolist(), "advantage": np.round(advantage, 6).tolist(),
                       "prompt_ids": list(ids), "zeroed": zeroed.astype(int).tolist()})
        if cfg.method == "darling":
            values["labels"] = labels.tolist()
        summary["values"] = values
        return summary

    # ---- logging -----------------------------------------------------------------------

    def _log(self, summary):
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    def _save_rollout(self, step, ids, originals, responses, q, parts, advantage, labels, skip=None):
        keep = [j for j in range(len(ids)) if skip is None or not skip[j]][:self.config.rollout_prompts]
        self.rollout_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.rollout_path, "a", encoding="utf-8") as f:
            for j in keep:
                row = {"step": step, "id": ids[j], "prompt": originals[j], "responses": [
                    {"text": responses[j][i], "rm": float(q[j, i]), "advantage": float(advantage[j, i]),
                     "label": int(labels[j, i]), **{name: float(parts[name][j, i]) for name in self.components()}}
                    for i in range(self.config.g)]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def config_dict(self):
        return asdict(self.config)


def baseline_messages(prompt):
    """The policy's input in both baselines: the original prompt as the only user turn (no primer, no template,
    no system prompt, G20n). The same text the reference responses were written for (cp.templates.direct_messages)."""
    return direct_messages(prompt)
