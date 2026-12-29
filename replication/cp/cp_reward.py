"""The Creative Priming reward as a TRL GRPOTrainer reward function (Algorithm "Creative Priming").

For one generation batch of primers (B prompts x G_CP primers, in TRL's order: the G_CP primers of a
prompt are consecutive) this module:

  1. builds the response-model input T(X, Y_CP) and samples G_resp responses per primer from the FROZEN
     response model (an OpenAI-compatible server, through cp.clients.ChatClient);
  2. asks the primer judge for J_CP (a second ChatClient), in parallel with step 1;
  3. scores every response with the reward model against the ORIGINAL prompt X (Eq. ck);
  4. embeds responses, primers and the cached reference responses with phi (Qwen3-Embedding-0.6B);
  5. computes Reward = C * D_intra * D_inter * J_CP * D_CP_intra * D_CP_inter (cp.rewards.cp_primer_rewards);
  6. returns one number per primer, flattened in TRL's order: either the paper's group advantage
     (r - mean) / sqrt(var + delta) (advantage="paper", use with TRL scale_rewards="none"), or the raw
     reward (advantage="raw", TRL then normalises it itself).

Every reward component is logged per call to a jsonl file, and full rollouts (primers, responses, scores)
can be saved every k calls.

Multiple processes (accelerate / torchrun): TRL calls the reward function on each process with only that
process's slice of the generation batch, and a prompt's G_CP primers can be split across processes. The
reward needs whole groups (D_inter, D_CP_intra) and the whole batch (D_CP_inter), so when
`self.accelerator` has num_processes > 1 every process sends its (id, prompt, primer) triples to all
processes (gather_object, concatenated in process order, which is the order TRL's own `gather` of the
rewards uses), the main process scores the full batch, broadcasts the list, and each process returns its
own slice [process_index * n_local : (process_index + 1) * n_local]. Only the main process needs the
response/judge clients, the reward model and the embedder. (Written to match TRL 1.20's
_calculate_rewards; not run here, this Mac has one device.)
"""

import gc
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from cp.discard import append_discard_ids, load_discard_ids
from cp.judges import (
    JUDGE_MAX_TOKENS,
    JUDGE_TEMPERATURE,
    is_refusal,
    parse_primer_judge_scores,
    primer_judge_messages,
)
from cp.rewards import cp_primer_rewards, group_advantages
from cp.templates import direct_messages, response_messages, strip_thinking

COMPONENTS = ("reward", "C", "D_intra", "D_inter", "J_CP", "D_CP_intra", "D_CP_inter")


@dataclass
class CPRewardConfig:
    g_cp: int = 8  # primers per prompt (must equal GRPOConfig.num_generations)
    g_resp: int = 8  # responses per primer
    T: float = -5.0  # quality gate threshold on the raw RM score
    tau: float = 1.0  # quality gate temperature
    use_deviation: bool = True  # False -> C = Q_frac (paper's "CP" row without deviation)
    advantage: str = "paper"  # "paper": return group advantages; "raw": return the raw reward
    delta: float = 1e-4  # GAP: delta in sqrt(var + delta), not given in the paper (RECIPE.md sec. 3)
    # Response model sampling during training (paper: temperature 1.0, top-p 0.9).
    resp_temperature: float = 1.0
    resp_top_p: float = 0.9
    resp_max_tokens: int = 1024  # GAP: not given; RECIPE.md sec. 3 pilot default
    resp_thinking: bool = False  # GAP: not given; RECIPE.md sec. 3 default (thinking off in training)
    # Primer judge decoding (GAP: not given; cp.judges defaults).
    judge_temperature: float = JUDGE_TEMPERATURE
    judge_max_tokens: int = JUDGE_MAX_TOKENS
    # GAP: G10. A judge answer that cannot be parsed is asked again up to judge_retries times at
    # judge_retry_temperature (0 = the paper's literal rule: no retries). Still failing:
    #   "zero": J_CP = 0 (the paper's rule);
    #   "mask": the primer gets advantage 0 and is left out of its group's mean and std (pilot fallback if
    #           the post-retry failure rate stays above about 2%; record as a deviation). Needs advantage="paper".
    # Outages (connection errors, timeouts, 5xx, 429, empty answers) never reach this rule: the client
    # waits and retries them (owner rule R3).
    judge_retries: int = 0
    judge_retry_temperature: float = 0.7
    judge_failure_mode: str = "zero"
    # GAP: G10 (owner rule R4). A judge refusal (no JSON, refusal wording) discards the whole prompt: all its
    # primers get advantage 0 and its id is added to the discard file.
    discard_refusals: bool = True
    rollout_every: int = 10  # save full rollouts every k reward calls (0 = never)
    rollout_prompts: int = 4  # how many prompts of the batch to save in a rollout


# --------------------------------------------------------------------------------------
# Reference responses R_ref (deviation), cached on disk
# --------------------------------------------------------------------------------------

class ReferenceStore:
    """G_ref reference responses per prompt from the INITIAL response model, prompted with the original
    prompt only (no primer): paper "The reference set ... consists of eight responses per prompt from the
    initial model checkpoint".

    Stored as jsonl lines {"id", "prompt", "responses": [...]}. Prompts that are not in the file yet are
    generated on demand with `client` (one parallel batch) and appended, so scripts/make_reference.py and
    training share one code path and an interrupted run resumes where it stopped.
    # GAP: the paper does not give the sampling settings of the reference set; we use the training
    # response settings (temperature 1.0, top-p 0.9, thinking off, max 1024 tokens).
    """

    def __init__(self, path, client=None, n=8, temperature=1.0, top_p=0.9, max_tokens=1024,
                 thinking=False):
        self.path = Path(path)
        self.client = client
        self.n = n
        self.sampling = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
                         "thinking": thinking}
        self.responses = {}
        self._lock = threading.Lock()
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.responses[row["id"]] = row["responses"]

    def __contains__(self, prompt_id):
        return prompt_id in self.responses

    def get_many(self, ids, prompts):
        """Reference responses for each (id, prompt), generating the missing ones."""
        missing = {}
        for pid, prompt in zip(ids, prompts):
            if pid not in self.responses and pid not in missing:
                missing[pid] = prompt
        if missing:
            if self.client is None:
                raise KeyError(f"{len(missing)} prompts have no reference responses and no client was given")
            keys = list(missing)
            texts = self.client.texts([direct_messages(missing[k]) for k in keys], n=self.n, **self.sampling)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    for k, resp in zip(keys, texts):
                        self.responses[k] = resp
                        f.write(json.dumps({"id": k, "prompt": missing[k], "responses": resp},
                                           ensure_ascii=False) + "\n")
        return [self.responses[pid] for pid in ids]


# --------------------------------------------------------------------------------------
# The reward function
# --------------------------------------------------------------------------------------

def _gather_object(obj):
    """accelerate.utils.gather_object: the concatenation of every process's list, in process order."""
    from accelerate.utils import gather_object

    return gather_object(obj)


def _broadcast_object_list(payload):
    """accelerate.utils.broadcast_object_list from the main process (in place); returns the list."""
    from accelerate.utils import broadcast_object_list

    broadcast_object_list(payload, from_process=0)
    return payload


def device_memory_gb():
    """GPU memory held by this process's torch allocator (MPS driver / CUDA reserved), in GB, or None."""
    try:
        import torch
    except ImportError:
        return None
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 1e9
    if torch.cuda.is_available():
        return torch.cuda.memory_reserved() / 1e9
    return None


def release_device_memory():
    """Give the torch allocator's cached GPU memory back to the system (MPS / CUDA).

    On a unified-memory Mac the reward model, the embedder and the policy share memory with the
    mlx_lm servers; PyTorch's caching allocator otherwise keeps the activation memory of the last
    forward pass, and a server can then die with a Metal "Insufficient Memory" error mid-batch.
    """
    try:
        import torch
    except ImportError:
        return
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def masked_group_advantages(r, valid, delta=1e-4):
    """group_advantages over the valid members of each row only; invalid members get advantage 0.

    r, valid: [B, G]. For a row with every member valid this is exactly cp.rewards.group_advantages. A row
    with no valid member is all 0. # GAP: G10 "mask" fallback (A = 0, left out of the group mean and std).
    """
    r = np.asarray(r, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    out = np.zeros_like(r)
    for j in range(r.shape[0]):
        v = valid[j]
        if v.any():
            out[j, v] = group_advantages(r[j, v][None, :], delta=delta)[0]
    return out


class UnloadingScorer:
    """Loads the reward model only to score, then frees it (G20d step 2, rm_unload).

    factory() must return a scorer with .score(prompts, responses) (cp.clients.RewardModelScorer). On a
    48 GB Mac this keeps the 16 GB RM out of memory while the policy trains and the servers generate.
    Loading again each step costs some seconds (the weights stay in the OS file cache).
    """

    def __init__(self, factory):
        self.factory = factory
        self.n_loads = 0

    def score(self, prompts, responses):
        scorer = self.factory()
        self.n_loads += 1
        try:
            return scorer.score(prompts, responses)
        finally:
            del scorer
            gc.collect()
            release_device_memory()


class OffloadedScorer:
    """Keeps a torch scorer (cp.clients.RewardModelScorer) in CPU memory and moves it to the GPU only for
    .score() calls. On a unified-memory Mac the CPU copy does not count against Metal's GPU working set,
    so the 16 GB reward model is not resident while the mlx servers generate responses and judgments.
    The two copies cost about a second each for an 8B bf16 model."""

    def __init__(self, scorer):
        self.scorer = scorer
        self.device = next(scorer.model.parameters()).device
        self.scorer.model.to("cpu")
        release_device_memory()

    def score(self, prompts, responses):
        self.scorer.model.to(self.device)
        try:
            return self.scorer.score(prompts, responses)
        finally:
            self.scorer.model.to("cpu")
            release_device_memory()


def completion_text(completion):
    """Primer text from one TRL completion: a string (standard format) or a list of chat messages
    (conversational format). Thinking spans are removed."""
    if isinstance(completion, str):
        return strip_thinking(completion)
    parts = [m.get("content") or "" for m in completion if m.get("role", "assistant") == "assistant"]
    return strip_thinking("".join(parts))


def _stats(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    return {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max())}


class CreativePrimingReward:
    """TRL reward function: reward_fn(prompts, completions, original_prompt, prompt_id, ...) -> list[float].

    response_client  ChatClient for the frozen response model pi_resp.
    judge_client     ChatClient (or cp.clients.CachedChatClient) for the primer judge J_CP.
    rm_scorer        object with .score(prompts, responses) -> list of raw RM scores (cp.clients.RewardModelScorer).
    embedder         object with .encode(texts) -> [n, D] unit-row array (cp.clients.Embedder, Qwen3-Embedding-0.6B).
    references       ReferenceStore (needed when config.use_deviation).
    config           CPRewardConfig.
    log_path         jsonl file: one line per call with every reward component's statistics and timings.
    rollout_path     jsonl file: full rollouts every config.rollout_every calls.
    discard_path     the discard file (cp.discard, owner rule R4): prompts listed there are never scored or
                     trained on, and prompts the judge refuses are added to it. None = no file.

    The dataset given to GRPOTrainer must have the columns "original_prompt" (the user prompt X, without the
    primer template) and "prompt_id"; TRL passes them to the reward function as keyword lists. Optional
    columns "template_id" and "primer_input_tokens" are only logged.
    With several processes only the main process needs the clients, scorers and references; the others
    can pass None for all of them (they only take part in the gather and the broadcast).

    Discarded prompts (owner rule R4). A prompt is "zeroed" in a step when its id is already in the discard
    set (it is then not sent to the response model, the judge or the RM at all) or when the judge refuses
    one of its primers in this step (its id is then added to the discard file). A zeroed prompt's G_CP
    primers all get advantage 0, so the policy gets no update from it (the KL term still acts, as for any
    zero-variance group). It is left out of the logged reward statistics that summarise groups.
    # GAP: G10/R4. D_CP_inter of the OTHER prompts still uses the zeroed prompt's primers. They are real
    # samples from the current policy in this step and D_CP_inter only measures distance to them; dropping
    # them would make every other prompt's reward depend on which prompts the judge refused, and could leave
    # fewer than 2 prompts. No gradient flows through them (their advantage is 0).
    """

    __name__ = "creative_priming"  # TRL names the reward in its logs from this

    def __init__(self, response_client, judge_client, rm_scorer, embedder, references=None,
                 config=None, log_path=None, rollout_path=None, discard_path=None):
        self.response_client = response_client
        self.judge_client = judge_client
        self.rm_scorer = rm_scorer
        self.embedder = embedder
        self.references = references
        self.config = config or CPRewardConfig()
        self.log_path = Path(log_path) if log_path else None
        self.rollout_path = Path(rollout_path) if rollout_path else None
        self.discard_path = Path(discard_path) if discard_path else None
        self.discarded = load_discard_ids(self.discard_path) if self.discard_path else set()
        self.n_refused_total = 0
        self.accelerator = None  # set by train_cp.py after the trainer exists (multi-process gather)
        self.release_memory = True  # empty the torch GPU cache after the RM and embedder run
        self.n_calls = 0
        self._ref_emb_cache = {}
        # Fields that other parts of the step add to this step's reward_log line (the minors check of
        # cp.minors_check.MinorsGuard runs before the step generates anything). Cleared after each logged call.
        self.step_extras = {}
        # Grader cost: the judge client's UsageMeter (cp.clients). The cost of a step is what the meter counted
        # since the previous logged call (so it includes this step's minors check); answers served from the
        # judge cache (R5) never reach the meter and cost 0.
        # GAP: owner request 2026-12-22 (log the grader cost). Our choices: the minors check of a step counts in
        # that step's cost; the start-up probe check and the probe passes count only in the total.
        self._cost_mark = self._meter_snapshot()
        # Billed vs ledger (start_billing_check): every billing_check_every logged calls the key's billed total
        # (free GET /key) is compared with the ledger, because a request cut off on our side may still be billed.
        self.billing_check_every = 0
        self._billing_base = None
        if self.config.advantage not in ("paper", "raw"):
            raise ValueError(f"advantage must be 'paper' or 'raw', got {self.config.advantage!r}")
        if self.config.judge_failure_mode not in ("zero", "mask"):
            raise ValueError(f"judge_failure_mode must be 'zero' or 'mask', got {self.config.judge_failure_mode!r}")
        if self.config.judge_failure_mode == "mask" and self.config.advantage != "paper":
            raise ValueError("judge_failure_mode='mask' needs advantage='paper' (TRL's own normalisation "
                             "cannot leave a primer out of its group's mean and std)")

    # ---- TRL entry point ---------------------------------------------------------------

    def __call__(self, prompts, completions, original_prompt=None, prompt_id=None, trainer_state=None,
                 log_metric=None, template_id=None, primer_input_tokens=None, **kwargs):
        if original_prompt is None or prompt_id is None:
            raise ValueError("the training dataset needs 'original_prompt' and 'prompt_id' columns")
        primers = [completion_text(c) for c in completions]
        if self.release_memory:
            # Seen live 2026-12-22: the policy's generation pass leaves its KV cache in PyTorch's MPS pool, and the
            # response server then ran out of Metal memory on its first batch. Give it back before any response.
            release_device_memory()
        step = int(trainer_state.global_step) if trainer_state is not None else self.n_calls
        n = len(primers)
        extras = [{"template_id": template_id[i] if template_id is not None else None,
                   "primer_input_tokens": primer_input_tokens[i] if primer_input_tokens is not None else None}
                  for i in range(n)]
        local = [(pid, x, p, e) for pid, x, p, e in zip(prompt_id, original_prompt, primers, extras)]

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
            for name in COMPONENTS:
                log_metric(f"cp/{name}", summary[name]["mean"])
            log_metric("cp/rm_score", summary["rm_score"]["mean"])
            log_metric("cp/judge_parse_fail", summary["judge_parse_fail"])
            log_metric("cp/judge_parse_fail_first", summary["judge_parse_fail_first"])
            log_metric("cp/zeroed_prompts", summary["n_zeroed_prompts"])
            log_metric("cp/frac_zero_variance_groups", summary["frac_zero_variance_groups"])
        return values

    # ---- scoring -----------------------------------------------------------------------

    def _score_flat(self, tuples, step):
        """Score a full generation batch given as a flat list of (id, prompt, primer[, extra]) in TRL's order."""
        g = self.config.g_cp
        if len(tuples) % g != 0:
            raise ValueError(f"batch of {len(tuples)} primers is not a multiple of G_CP={g}")
        B = len(tuples) // g
        ids, originals, primers, extras = [], [], [], []
        for j in range(B):
            block = tuples[j * g:(j + 1) * g]
            if len({t[0] for t in block}) != 1:
                raise ValueError(
                    f"primers {j * g}..{(j + 1) * g - 1} do not share one prompt id: TRL's order is not "
                    "G_CP consecutive primers per prompt (check num_generations == G_CP)"
                )
            ids.append(block[0][0])
            originals.append(block[0][1])
            primers.append([t[2] for t in block])
            extras.append([t[3] if len(t) > 3 else {} for t in block])
        out = self.score_batch(ids, originals, primers, step=step, extras=extras)
        flat = out["advantage" if self.config.advantage == "paper" else "reward"].ravel().tolist()
        return flat, out["summary"]

    # ---- grader cost (UsageMeter of the judge client) -----------------------------------

    def _judge_meter(self):
        meter = getattr(self.judge_client, "usage", None)  # CachedChatClient passes it through
        return meter if hasattr(meter, "snapshot") else None

    def _meter_snapshot(self):
        meter = self._judge_meter()
        return meter.snapshot() if meter is not None else None

    def reset_cost_mark(self):
        """Start the next step's cost window now (used after the start-up minors check of the probe prompts)."""
        self._cost_mark = self._meter_snapshot()

    def start_billing_check(self, every=10):
        """Remember the key's billed total and the ledger total now; afterwards every `every` logged calls the
        reward log gets judge_billed_usd_since_start (OpenRouter's own count, GET /key), judge_ledger_usd_since_start
        (our ledger) and judge_unledgered_usd (billed minus ledger). A clear positive gap means answers were billed
        but never reached the ledger (for example a request that timed out on our side). Other jobs using the same
        key at the same time also show up in the gap, and OpenRouter's count can lag by a little.
        # GAP: not in the paper (owner request: know the real cost). Our choice: a free GET every `every` steps.
        Does nothing for a judge that is not on OpenRouter (key_usage() gives None) or when every <= 0."""
        self.billing_check_every = int(every or 0)
        self._billing_base = None
        if self.billing_check_every <= 0:
            return None
        usage = self._key_usage()
        snap = self._meter_snapshot()
        if usage is not None and snap is not None:
            self._billing_base = (usage, snap["cost_usd"])
        return self._billing_base

    def _key_usage(self):
        fn = getattr(self.judge_client, "key_usage", None)
        if not callable(fn):
            return None
        try:
            return fn()
        except Exception:  # noqa: BLE001 (a diagnostic only)
            return None

    def _billing_fields(self, ledger_now, billing=True):
        out = {"judge_billed_usd_since_start": None, "judge_ledger_usd_since_start": None,
               "judge_unledgered_usd": None}
        if (not billing or self._billing_base is None or self.billing_check_every <= 0
                or self.n_calls % self.billing_check_every):
            return out
        usage = self._key_usage()
        if usage is None:
            return out
        billed = usage - self._billing_base[0]
        ledger = ledger_now - self._billing_base[1]
        return {"judge_billed_usd_since_start": round(billed, 8), "judge_ledger_usd_since_start": round(ledger, 8),
                "judge_unledgered_usd": round(billed - ledger, 8)}

    def _client_counters(self):
        """Totals of the judge client's special cases (cp.clients.ChatClient), None for clients without them."""
        out = {}
        for field, attr in (("judge_policy_blocks_total", "n_policy_blocks"),
                            ("judge_credit_waits_total", "n_credit_waits"),
                            ("judge_rejected_total", "n_rejected"),
                            ("judge_fatal_retries_total", "n_fatal_retries")):
            value = getattr(self.judge_client, attr, None)
            out[field] = int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        return out

    def _cost_fields(self, billing=True):
        """judge_cost_usd_step / _total, judge_providers (this window) and the unexpected-provider count (all None
        when the judge client has no UsageMeter: test fakes); the judge client's special-case totals; and, on a
        logged call every billing_check_every calls, the billed-vs-ledger fields (start_billing_check)."""
        now = self._meter_snapshot()
        counters = self._client_counters()
        if now is None:
            return {"judge_cost_usd_step": None, "judge_cost_usd_total": None, "judge_providers": None,
                    "judge_unexpected_provider_total": None, **counters, **self._billing_fields(0.0, billing)}
        d = type(self._judge_meter()).delta(now, self._cost_mark)
        self._cost_mark = now
        return {"judge_cost_usd_step": round(d["cost_usd"], 8), "judge_cost_usd_total": round(now["cost_usd"], 8),
                "judge_providers": d["providers"], "judge_unexpected_provider_total": int(now["n_unexpected"]),
                **counters, **self._billing_fields(now["cost_usd"], billing)}

    def _judge(self, convs, temperature, salt):
        kwargs = {"cache_salt": salt} if getattr(self.judge_client, "supports_cache_salt", False) else {}
        comps = self.judge_client.chat_many(convs, n=1, temperature=temperature,
                                            max_tokens=self.config.judge_max_tokens, **kwargs)
        return [(c[0].text, getattr(c[0], "finish_reason", "")) for c in comps]

    def score_batch(self, ids, originals, primers, step=0, extras=None, log=True):
        """Score B prompts x G_CP primers.

        ids, originals: lists of B prompt ids and original prompts. primers: B lists of G_CP primer texts.
        extras: optional B lists of G_CP dicts (template_id, primer_input_tokens), only logged.
        log: False scores without writing reward_log / rollouts or counting the call (probe passes).
        Returns a dict with every component as a [B, G_CP] array, "advantage" [B, G_CP], the responses
        [B][G_CP][G_resp], RM scores [B, G_CP, G_resp], judge details, "zeroed" [B] (prompts with advantage
        0: already discarded or refused now), "refused_ids" and a "summary" dict (also logged).
        """
        cfg = self.config
        B, G, R = len(ids), cfg.g_cp, cfg.g_resp
        if cfg.use_deviation and self.references is None:
            raise ValueError("use_deviation=True needs a ReferenceStore")
        if any(len(p) != G for p in primers):
            raise ValueError(f"each prompt needs exactly G_CP={G} primers")
        flat_primers = [p for group in primers for p in group]
        flat_originals = [originals[j] for j in range(B) for _ in range(G)]
        # Prompts already on the discard list are never sent to any model (owner rule R4).
        skipped = np.array([str(pid) in self.discarded for pid in ids], dtype=bool)
        # Prompts withheld by the minors check (cp.minors_check fallback, no substitute left): their text was replaced
        # by a placeholder before generation. They are on the discard list (skipped above), and their primers are
        # also left out of D_CP_inter and out of rollouts.jsonl.
        minors_now = (self.step_extras.get("minors_check") or {}) if log else {}
        withheld_ids = {str(x) for x in (minors_now.get("unreplaced_ids") or [])}
        withheld = np.array([str(pid) in withheld_ids for pid in ids], dtype=bool)
        active = [j for j in range(B) if not skipped[j]]
        active_flat = [j * G + i for j in active for i in range(G)]
        timings = {}
        judge_stats = {"retry_calls": 0}
        t_start = time.time()
        judge_retries_before = getattr(self.judge_client, "n_retries", 0)

        # 1 + 2: responses from the frozen response model and the primer judge, in parallel.
        def run_responses():
            t = time.time()
            convs = [response_messages(flat_originals[k], flat_primers[k]) for k in active_flat]
            comps = self.response_client.chat_many(
                convs, n=R, temperature=cfg.resp_temperature, top_p=cfg.resp_top_p,
                max_tokens=cfg.resp_max_tokens, thinking=cfg.resp_thinking,
            ) if convs else []
            timings["responses_s"] = time.time() - t
            return comps

        def run_judge():
            t = time.time()
            convs = {k: primer_judge_messages(flat_originals[k], flat_primers[k]) for k in active_flat}
            first = self._judge(list(convs.values()), cfg.judge_temperature, 0)
            texts = {k: text for k, (text, _) in zip(active_flat, first)}
            parsed = {k: parse_primer_judge_scores(texts[k]) for k in active_flat}
            # Per primer: was every attempt so far a refusal?
            all_refusals = {k: parsed[k] is None and is_refusal(text, finish)
                            for k, (text, finish) in zip(active_flat, first)}
            first_fail = {k for k in active_flat if parsed[k] is None}
            # GAP: G10/R4 (review fix). A discard is permanent, so refusals get the G10 retries like any other
            # failed answer. A primer counts as refused only if EVERY attempt is a refusal (no JSON grade,
            # not cut at max_tokens, refusal wording at the start); one refused primer then discards the
            # whole prompt. A one-off slip that a retry fixes is scored normally.
            for attempt in range(1, cfg.judge_retries + 1):
                todo = [k for k in active_flat if parsed[k] is None]
                if not todo:
                    break
                judge_stats["retry_calls"] += len(todo)
                new = self._judge([convs[k] for k in todo], cfg.judge_retry_temperature, attempt)
                for k, (text, finish) in zip(todo, new):
                    texts[k] = text
                    parsed[k] = parse_primer_judge_scores(text)
                    all_refusals[k] = all_refusals[k] and parsed[k] is None and is_refusal(text, finish)
            refused = {k for k in active_flat
                       if cfg.discard_refusals and parsed[k] is None and all_refusals[k]}
            timings["judge_s"] = time.time() - t
            return texts, parsed, refused, first_fail

        def run_references():
            t = time.time()
            refs = None
            if cfg.use_deviation and active:
                refs = self.references.get_many([ids[j] for j in active], [originals[j] for j in active])
            timings["references_s"] = time.time() - t
            return refs

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_resp = pool.submit(run_responses)
            f_judge = pool.submit(run_judge)
            f_refs = pool.submit(run_references)
            resp_comps, (texts, parsed, refused_flat, first_fail), active_refs = (
                f_resp.result(), f_judge.result(), f_refs.result())

        # Responses per primer, "" placeholders for skipped prompts (never scored: their advantage is 0).
        responses = [[""] * R for _ in range(B * G)]
        truncated = []
        for k, group in zip(active_flat, resp_comps):
            responses[k] = [c.text for c in group]
            truncated += [c.finish_reason == "length" for c in group]
        judge_texts = [texts.get(k, "") for k in range(B * G)]
        judge_parsed = [parsed.get(k) for k in range(B * G)]
        J = np.array([s["J"] if s is not None else 0.0 for s in judge_parsed]).reshape(B, G)
        refused_groups = sorted({k // G for k in refused_flat})
        refused_ids = [str(ids[j]) for j in refused_groups]
        zeroed = skipped.copy()
        zeroed[refused_groups] = True
        failed = np.zeros(B * G, dtype=bool)  # still unparseable after the retries (refusals excluded)
        for k in active_flat:
            failed[k] = judge_parsed[k] is None and k // G not in refused_groups
        failed = failed.reshape(B, G)
        if refused_ids:
            self.n_refused_total += len(refused_ids)
            self.discarded.update(refused_ids)
            new = append_discard_ids(self.discard_path, refused_ids) if self.discard_path else refused_ids
            print(f"[reward] step {step}: judge refused {len(refused_ids)} prompt(s) {refused_ids}; "
                  f"{len(new)} new id(s) added to the discard list (total refused this run: "
                  f"{self.n_refused_total})", flush=True)

        # 3: reward model on the ORIGINAL prompt (Eq. ck), active prompts only.
        t = time.time()
        rm_prompts = [flat_originals[k] for k in active_flat for _ in range(R)]
        rm_responses = [r for k in active_flat for r in responses[k]]
        q = np.zeros((B * G, R), dtype=np.float64)
        if rm_prompts:
            scores = np.asarray(self.rm_scorer.score(rm_prompts, rm_responses), dtype=np.float64)
            q[active_flat] = scores.reshape(len(active_flat), R)
        q = q.reshape(B, G, R)
        timings["reward_model_s"] = time.time() - t

        # 4: embeddings (phi). Skipped prompts get zero vectors (distance 1 to everything; unused).
        t = time.time()
        primer_emb = self.embedder.encode(flat_primers)
        D = primer_emb.shape[1]
        primer_emb = primer_emb.reshape(B, G, D)
        resp_emb = np.zeros((B * G, R, D), dtype=np.float32)
        if rm_responses:
            resp_emb[active_flat] = self.embedder.encode(rm_responses).reshape(len(active_flat), R, D)
        resp_emb = resp_emb.reshape(B, G, R, D)
        ref_emb = None
        if cfg.use_deviation:
            todo = [(ids[j], r) for j, r in zip(active, active_refs or []) if ids[j] not in self._ref_emb_cache]
            if todo:
                texts_ = [x for _, r in todo for x in r]
                emb = self.embedder.encode(texts_)
                pos = 0
                for pid, r in todo:
                    self._ref_emb_cache[pid] = emb[pos:pos + len(r)]
                    pos += len(r)
            ref_sizes = {len(self._ref_emb_cache[ids[j]]) for j in active}
            if len(ref_sizes) > 1:
                raise ValueError(f"reference sets have different sizes {ref_sizes}")
            n_ref = ref_sizes.pop() if ref_sizes else R
            ref_emb = np.zeros((B, n_ref, D), dtype=np.float32)
            for j in active:
                ref_emb[j] = self._ref_emb_cache[ids[j]]
        timings["embed_s"] = time.time() - t
        gpu_gb_before_release = device_memory_gb()
        if self.release_memory:
            release_device_memory()

        # 5: the reward and the advantage.
        parts = cp_primer_rewards(resp_emb, q, primer_emb, J, ref_emb=ref_emb,
                                  use_deviation=cfg.use_deviation, T=cfg.T, tau=cfg.tau,
                                  inter_mask=~withheld if withheld.any() else None)
        valid = ~zeroed[:, None] & np.ones((B, G), dtype=bool)
        if cfg.judge_failure_mode == "mask":
            valid &= ~failed
        advantage = masked_group_advantages(parts["reward"], valid, delta=cfg.delta)
        if cfg.advantage == "raw":
            # TRL normalises the raw reward per group itself: a constant row gives advantage 0.
            parts["reward"] = parts["reward"].copy()
            parts["reward"][zeroed] = 0.0
        timings["total_s"] = time.time() - t_start

        summary = self._summary(step, ids, flat_primers, parts, q, advantage, zeroed, skipped, refused_ids,
                                failed, first_fail, active_flat, judge_parsed, judge_stats, truncated,
                                rm_responses, extras, gpu_gb_before_release, timings,
                                getattr(self.judge_client, "n_retries", 0) - judge_retries_before)
        summary.update(self._cost_fields(billing=log))
        if log:
            extras_now, self.step_extras = self.step_extras, {}
            minors = extras_now.pop("minors_check", None)
            summary["n_minors_checked"] = minors["checked"] if minors else None
            summary["n_minors_flagged"] = minors["flagged"] if minors else None
            if minors:
                summary["minors_check"] = minors
            summary["n_withheld"] = int(withheld.sum())
            summary.update(extras_now)
            self._log(summary)
            if cfg.rollout_every and self.rollout_path and self.n_calls % cfg.rollout_every == 0:
                self._save_rollout(step, ids, originals, primers, responses, q, judge_parsed, parts,
                                   skip=withheld)
            self.n_calls += 1

        return {
            **parts,
            "advantage": advantage,
            "responses": [responses[j * G:(j + 1) * G] for j in range(B)],
            "rm_scores": q,
            "judge": [judge_parsed[j * G:(j + 1) * G] for j in range(B)],
            "judge_raw": [judge_texts[j * G:(j + 1) * G] for j in range(B)],
            "judge_failed": failed,
            "zeroed": zeroed,
            "refused_ids": refused_ids,
            "summary": summary,
        }

    def _summary(self, step, ids, flat_primers, parts, q, advantage, zeroed, skipped, refused_ids, failed,
                 first_fail, active_flat, judge_parsed, judge_stats, truncated, rm_responses, extras,
                 gpu_gb, timings, judge_transient_retries):
        cfg = self.config
        B, G = len(ids), cfg.g_cp
        keep = ~zeroed  # groups that train this step
        n_judged = max(1, len(active_flat))
        group_std = parts["reward"].std(axis=1)
        kept_std = group_std[keep]
        tokens = [e.get("primer_input_tokens") for row in (extras or []) for e in row]
        tokens = [t for t in tokens if t is not None]
        templates = [row[0].get("template_id") if row else None for row in (extras or [])]
        summary = {name: _stats(parts[name][keep] if keep.any() else parts[name]) for name in COMPONENTS}
        q_keep = q[keep] if keep.any() else q
        summary.update({
            "step": step,
            "call": self.n_calls,
            "n_prompts": B,
            "n_primers": B * G,
            "n_responses": len(rm_responses),
            "rm_score": _stats(q_keep),
            "frac_rm_above_T": float((q_keep > cfg.T).mean()),
            "advantage": _stats(advantage),
            "reward_group_std": float(group_std.mean()),
            # G20l / G3: groups whose reward does not vary give no policy signal (A = 0).
            # GAP: G20l. "Zero variance" means a group std below 1e-12 (float noise), counted over trained groups.
            "frac_zero_variance_groups": float((kept_std < 1e-12).mean()) if kept_std.size else 0.0,
            "frac_groups_std_below_1e-6": float((kept_std < 1e-6).mean()) if kept_std.size else 0.0,
            # G10: judge failure rate on the first answer and after the retries (refusals counted apart).
            "judge_parse_fail_first": float(len(first_fail) / n_judged) if active_flat else 0.0,
            "judge_parse_fail": float(failed.sum() / n_judged) if active_flat else 0.0,
            "judge_retry_calls": int(judge_stats["retry_calls"]),
            "judge_transient_retries": int(judge_transient_retries),
            "judge_failure_mode": cfg.judge_failure_mode,
            "judge_direct_address": float(np.mean([s is not None and s["direct_address"] == 1
                                                   for s in judge_parsed])),
            # R4: prompts with advantage 0 (already discarded, or refused by the judge now).
            "n_zeroed_prompts": int(zeroed.sum()),
            "n_skipped_discarded": int(skipped.sum()),
            "refused_ids": list(refused_ids),
            "n_refused_total": int(self.n_refused_total),
            "primer_chars": float(np.mean([len(p) for p in flat_primers])),
            "empty_primers": int(sum(len(p.strip()) == 0 for p in flat_primers)),
            # G20q: primer-model input length in tokens (template + prompt), when the trainer passes it.
            "primer_input_tokens": ({"mean": float(np.mean(tokens)), "max": int(max(tokens))} if tokens else None),
            "response_chars": float(np.mean([len(r) for r in rm_responses])) if rm_responses else 0.0,
            "frac_responses_truncated": float(np.mean(truncated)) if truncated else 0.0,
            "torch_gpu_gb": gpu_gb,
            "timings": timings,
            # Every factor for every primer ([B][G_CP] lists), so one can see which factor limits the reward.
            "values": {name: np.round(parts[name], 6).tolist() for name in COMPONENTS}
            | {"advantage": np.round(advantage, 6).tolist(), "prompt_ids": list(ids),
               "judge_failed": failed.astype(int).tolist(), "zeroed": zeroed.astype(int).tolist(),
               "template_ids": templates},
        })
        return summary

    # ---- logging -----------------------------------------------------------------------

    def _log(self, summary):
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    def _save_rollout(self, step, ids, originals, primers, responses, q, judge_parsed, parts, skip=None):
        G = self.config.g_cp
        keep = [j for j in range(len(ids)) if skip is None or not skip[j]][:self.config.rollout_prompts]
        self.rollout_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.rollout_path, "a", encoding="utf-8") as f:
            for j in keep:
                row = {
                    "step": step,
                    "id": ids[j],
                    "prompt": originals[j],
                    "primers": [
                        {
                            "text": primers[j][i],
                            "judge": judge_parsed[j * G + i],
                            **{name: float(parts[name][j, i]) for name in COMPONENTS},
                            "responses": responses[j * G + i],
                            "rm_scores": q[j, i].tolist(),
                        }
                        for i in range(G)
                    ],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def config_dict(self):
        return asdict(self.config)
