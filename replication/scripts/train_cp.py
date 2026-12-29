"""Train a creative priming model pi_CP with TRL's GRPOTrainer (paper Algorithm "Creative Priming").

The policy is the PRIMER model. Its input is the published creative primer template filled with the user
prompt; it samples G_CP primers per prompt (TRL num_generations). The reward function
(cp.cp_reward.CreativePrimingReward) sends each primer to the FROZEN response model and the primer judge
(two OpenAI-compatible servers), scores the responses with the reward model and the embedder, and returns
one number per primer.

Example (this Mac, small recipe of RECIPE.md section 4):

    .venv/bin/python scripts/train_cp.py --config configs/cp_small.yaml
    .venv/bin/python scripts/train_cp.py --policy_model Qwen/Qwen3-1.7B --prompts_per_step 8 \
        --response_url http://127.0.0.1:8090/v1 --judge_url http://127.0.0.1:8091/v1 --lora \
        --output_dir runs/cp_small

Settings come from argparse; --config FILE.yaml sets defaults with the same names (command-line flags win).

How the paper's GRPO maps onto TRL 1.20 (read from trl/trainer/grpo_trainer.py):
  * Batch. One optimizer step per generation batch of B prompts x G_CP primers: generation_batch_size =
    B * G_CP, gradient_accumulation_steps = steps_per_generation = B * G_CP / (micro_batch * processes),
    num_iterations = 1. So pi_old = pi at every update (paper: "Set pi_old <- pi" after each update); the
    importance ratio is exactly 1 and the clip (epsilon) only matters if you raise num_iterations.
    # GAP: "batch size of 256" is read as 256 PROMPTS per step (RECIPE.md), i.e. 2,048 primers.
  * Advantage. Paper: A = (r - mean) / sqrt(var_pop + delta) per prompt group. TRL "group" scaling is
    (r - mean) / (std_unbiased + 1e-4): Bessel-corrected std (x sqrt(G/(G-1)) = 1.069 for G=8) and the
    constant outside the square root. With --advantage paper (default) the reward function returns the
    paper's A itself and TRL runs with scale_rewards="none", so TRL's advantage A - mean(A) = A exactly.
    TRL's own "reward" log then shows advantages (mean 0); the real reward is in reward_log.jsonl.
    --advantage raw returns the raw reward and lets TRL normalise it (scale_rewards="group").
  * Loss. Paper: sequence-level ratio rho = pi(Y)/pi_old(Y), E over primers, no length normalisation,
    minus beta * KL. TRL's per-token loss with loss_type="dr_grpo" sums token terms and divides by
    (n_sequences * max_completion_length): with rho = 1 its gradient is E_i[A_i * sum_t grad log pi(y_t)]
    / max_completion_length, the paper's gradient up to a constant (AdamW is insensitive to a constant
    scale). The KL term is TRL's per-token k3 estimator exp(ref-logp) - (ref-logp) - 1, summed over the
    primer's tokens with the same normaliser, i.e. an estimate of KL(pi || pi_ref) per sequence, so beta
    keeps its meaning relative to the policy term. TRL's use_bias_correction_kl (default True) multiplies it
    by the token ratio (value 1 here), which makes its gradient sum_t (logp_t - ref_t) grad logp_t, the
    standard unbiased reverse-KL gradient. Reference: the initial policy (LoRA: adapters disabled; full
    fine-tune: a frozen copy TRL loads when beta != 0).
    TRL's default "dapo" divides by the number of tokens instead and "grpo" by each sequence's length.
  * Clip. epsilon -> TRL epsilon_low = epsilon_high = 0.2 (symmetric, as in the paper). TRL's own
    GRPOConfig.delta (a two-sided ratio cap) is a different thing from the paper's advantage delta and is
    asserted to stay None.
  * Advantage scale (check reward_log.jsonl): the reward is a product of six [0, 1] factors, so it is small
    (smoke run: mean 2.4e-3, within-group std 1.5e-4). A delta that is not much smaller than the group
    variance turns (r - mean) / sqrt(var + delta) into (r - mean) / sqrt(delta), i.e. no std normalisation,
    and makes the KL term relatively stronger; compare "advantage" std in reward_log.jsonl with 1.

GPU runs (CUDA, configs/cp_paper.yaml), e.g. one node:
    accelerate launch --config_file <DeepSpeed ZeRO-3 or FSDP config> scripts/train_cp.py \\
        --config configs/cp_paper.yaml
  * The frozen response model and the primer judge are plain OpenAI-compatible servers (`vllm serve`),
    called from rank 0 only (response_top_k -1 there, see DEFAULTS). Rank 0 also holds the reward model and
    the embedder.
  * The policy samples its primers with TRL's vLLM: vllm_mode "colocate" (a vLLM engine inside each training
    process, sharing the GPU: vllm_gpu_memory_utilization) or "server" (`trl vllm-serve --model <policy>` on
    other GPUs, at vllm_server_base_url). TRL pushes the policy's new weights into that engine every step, so
    it must never be the response-model server (check_vllm_servers refuses the same host:port).
  * vllm_is_correction (TRL's vllm_importance_sampling_correction) is off, see DEFAULTS.
  * Multi-process: TRL gives each rank a contiguous slice of the B x G_CP batch; CreativePrimingReward
    gathers all slices, scores the whole batch on rank 0 (so D_CP_inter sees every prompt of the step) and
    broadcasts. The process group therefore gets ddp_timeout (4 h), not NCCL's 10 minutes.

Pausing and resuming (owner rule R1; scripts/run_train_resumable.sh restarts it automatically):
  * With --resume auto (default) a rerun of the SAME command continues from the newest complete checkpoint in
    output_dir: weights, optimizer state, LR schedule, RNG state (CPU, and MPS, which HF does not save), global
    step and data position all come back through HF Trainer's resume_from_checkpoint, so training goes on with
    the next unseen prompts. --resume never refuses an output_dir that already has checkpoints; --resume PATH
    resumes from one checkpoint folder.
  * A checkpoint counts as complete only when its marker file (cp_checkpoint_complete.json) exists. The marker
    is written after every file of the checkpoint is flushed to disk (fsync; F_FULLFSYNC on macOS), and only
    then are older checkpoints deleted (save_total_limit). A crash while saving leaves the previous checkpoint intact.
  * The training prompts, the probe prompts and their order are frozen in output_dir/data_composition.json at
    the first start. A rerun rebuilds exactly that list, because the data position is "batches already seen"
    and would point at other prompts if the list changed. Prompts discarded later (judge refusals, R4) stay in
    the list but are skipped at scoring time: no model sees them and their advantage is 0.
  * Log lines written after the resumed checkpoint (by the step that was cut off) are moved from
    reward_log.jsonl, trainer_log.jsonl, rollouts.jsonl and probe_log.jsonl to *.replayed.jsonl, so each step
    appears once. Grader answers and RM scores are cached on disk (judge_cache.jsonl, rm_cache.jsonl), so the
    replayed step does not call the grader again for the same primers.
  * When training ends, output_dir/TRAINING_DONE is written; a rerun then exits at once with code 0.

Remote grader (owner decision 2026-12-22; configs/cp_small_final.yaml):
  * The primer grader is Llama-3.3-70B-Instruct on OpenRouter (judge_url https://openrouter.ai/api/v1), pinned to
    one DeepInfra endpoint with fallbacks off (--judge_provider). The API key is read from --judge_api_key_file by
    this process at start; it is never printed, logged or written anywhere.
  * Errors follow cp.clients.classify_error: outages and "out of credit" (HTTP 402) wait and retry for as long as it
    takes; a rejected key, an unknown model or a malformed request stops the run at once with exit code 78
    (EX_CONFIG), which scripts/run_train_resumable.sh does not restart.
  * Every paid grader answer is counted in output_dir/judge_cost_ledger.jsonl (one line per answer, no text), so the
    cost total survives a restart and a replayed step (served from judge_cache.jsonl) adds nothing.
    reward_log.jsonl has judge_cost_usd_step, judge_cost_usd_total and judge_providers.

Minors check (owner rule, not negotiable; on by default; cp/minors_check.py):
  * Before a step generates anything, every prompt of the step that was not checked before is classified by the
    training grader (MINOR_SEXUAL=YES / NO). A YES prompt goes on the discard list and is replaced in the batch by the
    next prompt of a fixed substitute pool (the frozen epoch-1 order at positions >= max_steps * prompts_per_step).
    A prompt already on the discard list is replaced without a new question. Verdicts (minors_check.jsonl) and
    substitutions (minors_substitutions.jsonl) are kept in output_dir, so a resume rebuilds the same batch without
    new calls. The probe prompts are checked the same way at the first start.
  * Turning it off needs --no_minors_check AND --allow_unchecked_prompts; --no_minors_check alone stops with exit 78.

Grader identity (R5): the answer-cache label and the minors verdicts carry judge_name, judge_model, judge_provider
and the URL host (judge_label). output_dir/judge_identity.json keeps them; a restart with another grader stops
with exit 78 unless --allow_judge_change.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULTS = {
    # models and servers
    "policy_model": "Qwen/Qwen3-1.7B",
    "response_url": "http://127.0.0.1:8090/v1",
    "response_model": "default_model",
    "response_native_n": False,
    # AUDIT FIX: None sends no top_k (right for mlx_lm.server, whose default is top_k=0). vLLM instead applies
    # Qwen3's generation_config.json (top_k=20) to every request that sends no top_k, so pass -1 there to sample
    # with temperature / top-p only, as the paper describes. Also used for the reference set.
    # GAP: G20a. configs/cp_small_final.yaml sends top_k 0 (MLX's "off") explicitly.
    "response_top_k": None,
    "resp_min_p": None,  # GAP: G20a. None sends nothing; 0.0 sends min_p = 0 (off) explicitly
    # GAP: G20k (R3 applied to the response server too; review fix). An outage of the response server is waited
    # out like a grader outage (None = retry for as long as it takes, each wait capped), not turned into a crash.
    "response_max_retries": None,
    "response_max_backoff": 600.0,
    "judge_url": "http://127.0.0.1:8091/v1",
    "judge_model": "default_model",
    # GAP: G20k (R5). Label of the grader in the answer cache key; None = judge_model. Review fix: required
    # when judge_model is "default_model" (mlx_lm.server answers that name for ANY model), so two graders' answers cannot mix.
    "judge_name": None,
    "judge_timeout": 900.0,  # seconds per grader request before it counts as a timeout (then retried, R3)
    "judge_native_n": False,
    # Remote grader (owner decision 2026-12-22). None = a local server with api_key "EMPTY". A path: a file holding
    # just the key, or KEY=VALUE lines (OPENROUTER_API_KEY=...). Read at start by this process only.
    "judge_api_key_file": None,
    # None = no routing field. An OpenRouter provider slug or endpoint tag ("deepinfra/turbo"): every grader request
    # is pinned to it with allow_fallbacks false and asks for its cost (usage.include).
    "judge_provider": None,
    # Owner rule (not negotiable): classify every prompt before its step generates anything (cp/minors_check.py).
    # On by default for every config and command line. Review fix: it used to be off unless a config turned it on.
    "minors_check": True,
    # Turning the minors check off needs this too (a deliberate double opt-out, as in scripts/make_reference.py):
    # only for data known to be clean. Otherwise --no_minors_check stops at start with exit code 78.
    "allow_unchecked_prompts": False,
    # GAP: G20k (R5, review fix). A start whose grader identity (judge_name, judge_model, judge_provider, URL host)
    # differs from the one in output_dir/judge_identity.json stops with exit 78, unless this is set.
    "allow_judge_change": False,
    # Every N logged steps, compare the cost ledger with the key's billed total (free GET /key). 0 = off.
    "judge_billing_check_every": 10,
    # Owner rule R3: grader outages (connection errors, timeouts, HTTP 408/425/429/5xx, empty answers) are
    # retried for as long as it takes (None), each wait capped at judge_max_backoff seconds.
    "judge_max_retries": None,
    "judge_max_backoff": 600.0,
    "rm_model": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
    "rm_batch_size": 8,
    "rm_dtype": "bfloat16",
    "rm_offload": True,  # keep the RM in CPU memory between scoring calls (unified-memory Macs)
    "rm_unload": False,  # GAP: G20d step 2. Load the RM only to score, then free it (wins over rm_offload)
    "embed_model": "Qwen/Qwen3-Embedding-0.6B",
    "embed_batch_size": 32,
    "response_concurrency": 16,  # requests in flight to the response server (match its batch size)
    "judge_concurrency": 8,  # requests in flight to the judge server
    # Owner rule R5: answer caches in output_dir (judge_cache.jsonl, rm_cache.jsonl).
    "judge_cache": True,
    "rm_cache": True,
    # data
    "train_file": str(ROOT / "data/prepared/train_cp.jsonl"),
    "limit_prompts": None,
    "reference_file": None,  # default: <output_dir>/reference.jsonl
    "discard_file": str(ROOT / "data/prepared/discard_ids.json"),  # owner rule R4 (cp/discard.py)
    # GAP: G11. None = the published template for every prompt (old behaviour); a folder = the template pool.
    "primer_template_dir": None,
    "primer_template_seed": 0,
    # GAP: G17. Held-out probe prompts (removed from training), scored without gradient at probe_steps.
    "probe_prompts": 0,  # 0 = no probes; must be a multiple of prompts_per_step (groups of B prompts)
    "probe_steps": "0,25,50",
    # GRPO
    "prompts_per_step": 8,  # B (paper 256)
    "g_cp": 8,
    "g_resp": 8,
    "micro_batch": 8,  # completions per forward/backward pass (per_device_train_batch_size)
    "learning_rate": 1e-6,
    "epochs": 2.0,
    "max_steps": -1,
    "beta": 0.04,  # GAP: KL weight not given (RECIPE.md sec. 3)
    "epsilon": 0.2,  # GAP: clip not given (RECIPE.md sec. 3)
    "delta": 1e-4,  # GAP: delta in sqrt(var + delta) not given (RECIPE.md sec. 3)
    "loss_type": "dr_grpo",
    "advantage": "paper",
    "lr_scheduler_type": "constant",  # GAP: schedule not given; RECIPE.md says AdamW, no warmup
    "weight_decay": 0.0,  # GAP: not given
    "max_grad_norm": 1.0,  # GAP: not given (TRL default)
    "optim": None,  # None = the HF default; GAP: G6 chooses adamw_torch_fused
    "adam_beta1": 0.9,  # GAP: G6
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "seed": 0,
    # sampling
    "primer_max_tokens": 512,  # GAP: RECIPE.md sec. 3
    "primer_temperature": 1.0,
    "primer_top_p": 0.9,
    "primer_min_p": None,  # GAP: G20a. None leaves TRL's default (off); 0.0 passes "off" explicitly
    "primer_thinking": False,  # GAP: RECIPE.md sec. 3
    "resp_temperature": 1.0,
    "resp_top_p": 0.9,
    "resp_max_tokens": 1024,  # GAP: RECIPE.md sec. 3
    "resp_thinking": False,  # GAP: RECIPE.md sec. 3
    "judge_max_tokens": 4096,
    "judge_temperature": 0.0,
    # GAP: G10. Retries for judge answers that arrive but cannot be parsed, then J_CP = 0 ("zero") or masked.
    "judge_retries": 0,
    "judge_retry_temperature": 0.7,
    "judge_failure_mode": "zero",
    # reward
    "T": -5.0,
    "tau": 1.0,
    "use_deviation": True,
    # model / memory
    "lora": True,
    "lora_r": 16,  # GAP: the paper does full fine-tuning; LoRA is our small-hardware substitute
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "dtype": "bfloat16",
    "bf16_mixed_precision": False,
    "gradient_checkpointing": True,
    "ref_dtype": None,  # GAP: G20d step 1. None = TRL's default (the policy's dtype); "bfloat16" halves it
    "freeze_embeddings": False,  # GAP: G20d step 3. Freeze the (tied) embedding / lm_head matrix
    "use_cpu": False,  # train on the CPU (tests)
    # vLLM for the policy's own generation (GPU runs; see "GPU runs" in the module docstring)
    "use_vllm": False,
    "vllm_mode": "colocate",  # TRL's default; "server" needs `trl vllm-serve` (NOT the response-model server)
    "vllm_server_base_url": None,  # server mode only; None means TRL's default http://0.0.0.0:8000
    # REVIEW FIX: TRL's vllm_importance_sampling_correction (default on) refuses top_p < 1 with top_k = 0 at
    # GRPOConfig() time, so configs/cp_paper.yaml crashed before training. # GAP: the paper has no such
    # correction (on-policy, ratio = 1); off keeps the paper's sampling (top-p 0.9, no top-k) and its loss.
    "vllm_is_correction": False,
    "vllm_gpu_memory_utilization": 0.3,  # colocate mode: vLLM's share of each GPU (TRL default)
    "vllm_max_model_length": None,  # colocate mode: context length; None = the model's own maximum
    "vllm_tensor_parallel_size": 1,  # colocate mode
    # distributed
    # REVIEW FIX: ranks > 0 wait inside the reward's broadcast while rank 0 scores the whole batch (2,048 primers
    # x 8 responses + 2,048 judge calls in the paper recipe). NCCL's default timeout is 10 minutes.
    "ddp_timeout": 14400,  # seconds
    # output, checkpoints, resume (owner rule R1; GAP: G20k)
    "output_dir": str(ROOT / "runs/cp"),
    "save_steps": 25,
    "save_total_limit": None,  # None keeps every checkpoint
    "resume": "auto",  # auto | never | path to a checkpoint folder
    "export_weights_steps": "",  # e.g. "100,175,200": weights-only copies for eval (GAP: G20k)
    "export_dtype": "bfloat16",
    "rollout_every": 10,
    "rollout_prompts": 4,
    "merge_at_end": False,
}

BOOL_KEYS = [k for k, v in DEFAULTS.items() if isinstance(v, bool)]
INT_KEYS_DEFAULT_NONE = ("limit_prompts", "response_top_k", "vllm_max_model_length", "judge_max_retries",
                         "save_total_limit", "response_max_retries")
FLOAT_KEYS_DEFAULT_NONE = ("resp_min_p", "primer_min_p")
LIST_KEYS = ("probe_steps", "export_weights_steps")  # comma-separated ints on the command line, lists in YAML

COMPLETE_MARKER = "cp_checkpoint_complete.json"
EXPORT_MARKER = "cp_export_complete.json"
DONE_MARKER = "TRAINING_DONE"
LOGS_TO_TRIM = {  # file -> keep lines whose "step" is < (strict) or <= the resumed step
    "reward_log.jsonl": "<",  # the reward call of step N+1 logs global_step N
    "rollouts.jsonl": "<",
    "trainer_log.jsonl": "<=",  # TRL logs after the optimizer step, with the new global_step
    "probe_log.jsonl": "<=",  # the probe at step N runs before checkpoint N is written
}


def _yaml_value(key, value):
    """REVIEW FIX: PyYAML (YAML 1.1) reads `1e-6` (no dot) as the STRING "1e-6", and argparse does not convert
    defaults, so a config line `learning_rate: 1e-6` would reach GRPOConfig as a string. Cast numbers to the
    type of the setting. Lists (probe_steps, export_weights_steps) become comma-separated strings."""
    default = DEFAULTS[key]
    if key in LIST_KEYS and isinstance(value, (list, tuple)):
        return ",".join(str(int(v)) for v in value)
    if value is None or not isinstance(value, str):
        if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        return value
    if isinstance(default, float) or key in FLOAT_KEYS_DEFAULT_NONE:
        return float(value)
    if (isinstance(default, int) and not isinstance(default, bool)) or key in INT_KEYS_DEFAULT_NONE:
        return int(value)
    return value


def int_list(text):
    """"0,25,50" -> [0, 25, 50]; "" or None -> []."""
    if text is None:
        return []
    if isinstance(text, (list, tuple)):
        return [int(x) for x in text]
    return [int(x) for x in str(text).replace(" ", "").split(",") if x != ""]


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    defaults = dict(DEFAULTS)
    if known.config:
        import yaml

        with open(known.config) as f:
            loaded = yaml.safe_load(f) or {}
        unknown = set(loaded) - set(DEFAULTS)
        if unknown:
            raise SystemExit(f"unknown keys in {known.config}: {sorted(unknown)}")
        defaults.update({k: _yaml_value(k, v) for k, v in loaded.items()})

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file with defaults (same names as the flags)")
    for key, value in DEFAULTS.items():
        if key in BOOL_KEYS:
            ap.add_argument(f"--{key}", dest=key, action="store_true")
            ap.add_argument(f"--no_{key}", dest=key, action="store_false")
        else:
            typ = type(value) if value is not None else str
            if key in INT_KEYS_DEFAULT_NONE:
                typ = int
            if key in FLOAT_KEYS_DEFAULT_NONE:
                typ = float
            ap.add_argument(f"--{key}", type=typ)
    ap.set_defaults(**defaults)
    return ap.parse_args(argv)


# --------------------------------------------------------------------------------------
# Data: frozen composition (training ids, probe ids), dataset
# --------------------------------------------------------------------------------------

def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def full_fsync(fd):
    """Flush one open file (or folder) to the disk itself.

    # GAP: G20k (owner rule R1, review fix). On macOS os.fsync only hands the data to the drive, which may keep
    # it in its own write cache; after a power cut the checkpoint marker could survive while optimizer.pt does
    # not. fcntl F_FULLFSYNC asks the drive to write its cache out. Other systems: plain fsync.
    """
    if sys.platform == "darwin":
        import fcntl

        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass  # some file systems do not support it; fall back to fsync
    os.fsync(fd)


def _atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        full_fsync(f.fileno())
    os.replace(tmp, path)


def data_composition(args, out):
    """The frozen list of training ids and probe ids for this output_dir (see "Pausing and resuming").

    # GAP: G20k (R1). Frozen at the first start so the resumed data position points at the same prompts.

    First start: the prompts of train_file (limit_prompts), minus the discard list (owner rule R4a), minus
    `probe_prompts` probe prompts drawn with the run seed (GAP: G17), in file order. Written to
    out/data_composition.json and reused unchanged by every later start.
    """
    from cp.discard import load_discard_ids

    path = Path(out) / "data_composition.json"
    if path.exists():
        comp = json.loads(path.read_text())
        if Path(comp["train_file"]).resolve() != Path(args.train_file).resolve():
            print(f"WARNING: {path} was built from {comp['train_file']}, not {args.train_file}; "
                  "keeping the frozen composition", flush=True)
        if len(comp["probe_ids"]) != int(args.probe_prompts):
            print(f"WARNING: {path} holds {len(comp['probe_ids'])} probe prompts, not probe_prompts="
                  f"{args.probe_prompts}; keeping the frozen composition (use a new output_dir to change it)",
                  flush=True)
        return comp
    from cp.data import load_train_prompts

    # GAP: R4 (review fix). Read the file without the loader's default discard list, so --discard_file is the only list
    # used and the counts below are right. limit_prompts applies after the discards (as in load_train_prompts).
    rows = load_train_prompts(args.train_file, skip_discarded=False)
    discard = load_discard_ids(args.discard_file)
    kept = [r for r in rows if str(r["id"]) not in discard]
    n_discarded = len(rows) - len(kept)
    if args.limit_prompts:
        kept = kept[:args.limit_prompts]
    n_probe = int(args.probe_prompts)
    probe_ids = []
    if n_probe:
        import numpy as np

        if n_probe % args.prompts_per_step:
            raise SystemExit(f"probe_prompts ({n_probe}) must be a multiple of prompts_per_step "
                             f"({args.prompts_per_step}): probes are scored in groups of B prompts")
        if n_probe >= len(kept):
            raise SystemExit(f"probe_prompts ({n_probe}) leaves no training prompts ({len(kept)} prompts)")
        pick = np.random.default_rng(args.seed).choice(len(kept), size=n_probe, replace=False)
        probe_ids = [str(kept[i]["id"]) for i in pick]
    probe_set = set(probe_ids)
    comp = {
        "train_file": str(args.train_file),
        "limit_prompts": args.limit_prompts,
        "discard_file": args.discard_file,
        "n_in_file": len(rows),
        "n_discarded_at_start": n_discarded,  # ids of the file that are on the discard list
        "seed": args.seed,
        "probe_ids": probe_ids,
        "train_ids": [str(r["id"]) for r in kept if str(r["id"]) not in probe_set],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, json.dumps(comp, indent=1))
    print(f"data composition: {len(rows)} prompts in file, {comp['n_discarded_at_start']} on the discard list, "
          f"{len(probe_ids)} probe prompts, {len(comp['train_ids'])} training prompts -> {path}", flush=True)
    return comp


def rows_by_id(train_file, ids):
    """Rows of train_file for the given ids, in that order (read directly, so a filter added to the loader
    later cannot shift a frozen composition)."""
    table = {str(r["id"]): r for r in _read_jsonl(train_file)}
    missing = [i for i in ids if i not in table]
    if missing:
        raise SystemExit(f"{len(missing)} ids of the frozen composition are not in {train_file} "
                         f"(first: {missing[:3]}); the training file changed under this output_dir")
    return [table[i] for i in ids]


def template_pool(args):
    if not args.primer_template_dir:
        return None
    from cp.templates import TemplatePool

    pool = TemplatePool(args.primer_template_dir, seed=args.primer_template_seed)
    print(f"primer template pool: {len(pool)} templates from {args.primer_template_dir} "
          f"(seed {args.primer_template_seed})", flush=True)
    return pool


def build_dataset(args, rows=None, pool=None):
    """TRL dataset: prompt (primer-model chat input), original_prompt, prompt_id, template_id.

    rows None reads train_file directly (old behaviour, used by tests). With a template pool the "prompt"
    column holds the visit-0 draw; CPGRPOTrainer replaces it per visit (GAP: G11).
    """
    from datasets import Dataset

    from cp.templates import primer_messages

    if rows is None:
        from cp.data import load_train_prompts
        from cp.discard import load_discard_ids

        discard = load_discard_ids(getattr(args, "discard_file", None))  # GAP: R4 (review fix): only --discard_file
        rows = [r for r in load_train_prompts(args.train_file, skip_discarded=False) if str(r["id"]) not in discard]
        rows = rows[:args.limit_prompts] if args.limit_prompts else rows
    items = []
    for r in rows:
        if pool is None:
            msgs, name = primer_messages(r["prompt"]), "published"
        else:
            msgs, idx = pool.messages(r["prompt"], str(r["id"]), 0)
            name = pool.names[idx]
        items.append({"prompt": msgs, "original_prompt": r["prompt"], "prompt_id": str(r["id"]),
                      "template_id": name})
    return Dataset.from_list(items)


def epoch_order(n, seed, shuffle=True, epoch=0):
    """Dataset indices in the order training visits them in `epoch` (0 = the first epoch): the permutation that
    TRL's RepeatSampler draws, with the generator seeded as EpochRepeatSampler.set_epoch seeds it (seed + epoch).
    Positions [k * B, (k + 1) * B) are the prompts of step k of that epoch."""
    if not shuffle:
        return list(range(n))
    import torch

    g = torch.Generator()
    g.manual_seed(int(seed) + int(epoch))
    return torch.randperm(n, generator=g).tolist()


def substitute_pool(n, seed, max_steps, prompts_per_step, shuffle=True):
    """Dataset indices of the minors-check substitute pool: the frozen epoch-1 order at positions at or beyond
    max_steps * prompts_per_step, which training never visits, in that order.

    # GAP: owner rule (minors check). A run defined by epochs (max_steps <= 0), or one whose steps cover the whole
    # first epoch, visits every prompt, so its pool is empty and a flagged prompt falls back to "skipped by the
    # reward and masked out of the loss" (cp/minors_check.py).
    """
    if max_steps is None or int(max_steps) <= 0:
        return []
    horizon = int(max_steps) * int(prompts_per_step)
    return epoch_order(n, seed, shuffle)[horizon:] if horizon < n else []


def batch_layout(args, world_size):
    """per_device_train_batch_size, gradient_accumulation_steps (= steps_per_generation)."""
    gen = args.prompts_per_step * args.g_cp
    if args.prompts_per_step < 2:
        raise SystemExit("prompts_per_step must be >= 2 (D_CP_inter compares primers across prompts)")
    if gen % (args.micro_batch * world_size) != 0:
        raise SystemExit(f"prompts_per_step * g_cp = {gen} must be divisible by micro_batch * processes "
                         f"= {args.micro_batch * world_size}")
    return args.micro_batch, gen // (args.micro_batch * world_size)


def _host_port(url):
    """(host, port) of a URL, with every name for this machine mapped to "localhost"."""
    from urllib.parse import urlparse

    u = urlparse(url)
    host = u.hostname or ""
    if host in ("", "0.0.0.0", "localhost", "127.0.0.1", "::1", "::"):
        host = "localhost"
    return host, u.port or (443 if u.scheme == "https" else 80)


def check_vllm_servers(args):
    """REVIEW FIX: in vllm_mode="server", TRL pushes the policy's weights into the vLLM server at
    vllm_server_base_url after every optimizer step. If that address were the response-model (or judge) server,
    the "frozen" response model would silently become the policy. Refuse that configuration."""
    if not (args.use_vllm and args.vllm_mode == "server"):
        return
    policy = _host_port(args.vllm_server_base_url or "http://0.0.0.0:8000")  # TRL's default host and port
    for name in ("response_url", "judge_url"):
        if _host_port(getattr(args, name)) == policy:
            raise SystemExit(
                f"vllm_server_base_url ({args.vllm_server_base_url or 'TRL default http://0.0.0.0:8000'}) is the "
                f"same server as {name} ({getattr(args, name)}). TRL overwrites the weights of the policy's vLLM "
                "server every step; the response model and the judge must be separate, frozen servers."
            )


# --------------------------------------------------------------------------------------
# Checkpoints: completeness marker, rotation, resume, log trimming (owner rule R1)
# --------------------------------------------------------------------------------------

def _step_of(path):
    try:
        return int(Path(path).name.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return None


def checkpoint_dirs(out):
    """[(step, path)] of the checkpoint-N folders in out, sorted by step."""
    found = []
    for p in Path(out).glob("checkpoint-*"):
        step = _step_of(p)
        if p.is_dir() and step is not None:
            found.append((step, p))
    return sorted(found)


def _trainer_state_ok(path):
    try:
        json.loads((Path(path) / "trainer_state.json").read_text())
        return True
    except (OSError, ValueError):
        return False


def is_complete_checkpoint(path):
    """Our marker is there and trainer_state.json parses.

    # GAP: G20k (R1). Checkpoints written before the marker existed count only if trainer_state.json parses,
    # optimizer.pt and an rng_state*.pth file exist, and there are no temporary files (review fix: a folder
    # cut off inside HF's save, with a half-written trainer_state.json, must not be resumed from).
    """
    path = Path(path)
    if not _trainer_state_ok(path):
        return False
    if (path / COMPLETE_MARKER).exists():
        return True
    return ((path / "optimizer.pt").exists() and any(path.glob("rng_state*.pth"))
            and not any(path.glob("*.tmp*")))


def find_resume_checkpoint(out, mode):
    """The checkpoint to resume from, or None. mode: "auto", "never" or a checkpoint folder."""
    mode = str(mode or "auto")
    found = checkpoint_dirs(out)
    if mode == "never":
        if found:
            raise SystemExit(f"--resume never, but {out} already has checkpoints ({found[-1][1].name}); "
                             "use a new output_dir or --resume auto")
        return None
    if mode == "auto":
        complete = [p for _, p in found if is_complete_checkpoint(p)]
        for _, p in found:
            if not is_complete_checkpoint(p):
                print(f"skipping incomplete checkpoint {p} (no {COMPLETE_MARKER} or a broken trainer_state.json; "
                      "cut off while saving)", flush=True)
        return complete[-1] if complete else None
    path = Path(mode)
    if not is_complete_checkpoint(path):
        raise SystemExit(f"--resume {path}: not a complete checkpoint folder")
    return path


def fsync_tree(path):
    """Flush every file under path (and the folders) to disk."""
    for root, _dirs, files in os.walk(path):
        for name in files:
            fd = os.open(os.path.join(root, name), os.O_RDONLY)
            try:
                full_fsync(fd)
            finally:
                os.close(fd)
        fd = os.open(root, os.O_RDONLY)
        try:
            full_fsync(fd)
        finally:
            os.close(fd)


def mark_complete(path, step):
    fsync_tree(path)
    _atomic_write_text(Path(path) / COMPLETE_MARKER, json.dumps({"step": int(step), "time": time.time()}))
    fd = os.open(path, os.O_RDONLY)
    try:
        full_fsync(fd)
    finally:
        os.close(fd)
    progress = os.environ.get("CP_PROGRESS_FILE")
    if progress:  # read by scripts/run_train_resumable.sh to see that a start made progress
        try:
            _atomic_write_text(progress, str(int(step)))
        except OSError as err:
            print(f"WARNING: could not write the progress file {progress}: {err}", flush=True)


def rotate_complete_checkpoints(out, keep, newest):
    """Keep `newest` (just written and marked) and the keep - 1 most recently completed others; delete the rest
    (older checkpoints and folders left incomplete by a crash). Called only after `newest` is marked complete."""
    if keep is None or keep <= 0:
        return []
    newest = Path(newest).resolve()
    others = []
    for _, p in checkpoint_dirs(out):
        if p.resolve() == newest:
            continue
        marker = p / COMPLETE_MARKER
        others.append((marker.stat().st_mtime if marker.exists() else -1.0, p))
    others.sort()  # oldest first; incomplete ones (-1) first of all
    survivors = [p for t, p in others if t >= 0][-(keep - 1):] if keep > 1 else []
    deleted = []
    for _, p in others:
        if p not in survivors:
            shutil.rmtree(p, ignore_errors=True)
            deleted.append(p)
    return deleted


def trim_logs_for_resume(out, step):
    """Move log lines written after checkpoint `step` (by the step that was cut off) to <name>.replayed.jsonl,
    so every step appears once after the resume (GAP: G20k "dedupe reward_log.jsonl by step").

    step None: a restart with no complete checkpoint (training starts again at step 0). Every reward, rollout
    and trainer line is moved (review fix). probe_log keeps its step-0 line: the initial weights and the
    probe seed are the same, so the step-0 probe would give the same result.
    """
    moved = {}
    for name, op in LOGS_TO_TRIM.items():
        path = Path(out) / name
        if not path.exists():
            continue
        if step is None:
            op, step_ = "<", (1 if name == "probe_log.jsonl" else -1)
        else:
            step_ = step
        keep, drop = [], []
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not line.strip():
                continue
            try:
                s = int(json.loads(line).get("step", -1))
            except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
                drop.append(line)  # a line cut short by the crash
                continue
            ok = s < step_ if op == "<" else s <= step_
            (keep if ok else drop).append(line if line.endswith("\n") else line + "\n")
        if drop:
            with open(path.with_name(path.stem + ".replayed.jsonl"), "a", encoding="utf-8") as f:
                f.writelines(drop)
            _atomic_write_text(path, "".join(keep))
            moved[name] = len(drop)
    return moved


# --------------------------------------------------------------------------------------
# Callbacks: jsonl log, bf16 weight exports, probe passes
# --------------------------------------------------------------------------------------

class JsonlLogCallback:
    """Appends every TRL log (loss, kl, entropy, completion lengths, step time, cp/* metrics) to a jsonl."""

    def __init__(self, path):
        from transformers import TrainerCallback

        self.path = Path(path)
        outer = self

        class _CB(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and state.is_world_process_zero:
                    with open(outer.path, "a") as f:
                        f.write(json.dumps({"step": state.global_step, "time": time.time(), **logs}) + "\n")

        self.callback = _CB()


def export_weights(model, tokenizer, dest, dtype="bfloat16"):
    """Weights-only copy of the policy for evaluation (GAP: G20k), written to dest via a temporary folder and
    one rename. Full fine-tune: the weights cast to `dtype` (tied tensors stay tied). LoRA: the adapter only
    (merge it with scripts/merge_lora.py before eval)."""
    import torch

    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    if hasattr(model, "peft_config"):
        model.save_pretrained(str(tmp))
        kind = "lora_adapter"
    else:
        target = getattr(torch, dtype)
        cast = {}
        state = {}
        for name, tensor in model.state_dict().items():
            key = (tensor.data_ptr(), tensor.dtype, tuple(tensor.shape))
            if key not in cast:  # keep tied weights (embedding / lm_head) as one tensor
                cast[key] = tensor.detach().to(device="cpu", dtype=target) if tensor.is_floating_point() \
                    else tensor.detach().cpu()
            state[name] = cast[key]
        model.save_pretrained(str(tmp), state_dict=state)
        cfg_path = tmp / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            for k in ("dtype", "torch_dtype"):
                if k in cfg:
                    cfg[k] = dtype
            cfg.setdefault("dtype", dtype)
            cfg_path.write_text(json.dumps(cfg, indent=2))
        del cast, state
        kind = f"full_{dtype}"
    if tokenizer is not None:
        tokenizer.save_pretrained(str(tmp))
    (tmp / EXPORT_MARKER).write_text(json.dumps({"kind": kind, "time": time.time()}))
    fsync_tree(tmp)
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(tmp, dest)
    return kind


def drop_stale_exports(out, resume_step):
    """Delete export_step_N folders with N > resume_step (resume_step None: training restarts at step 0).

    # GAP: G20k (review fix). An export is written in on_step_end, before checkpoint N. If the run is cut off
    # in between, it resumes from N - 1 and redoes step N with new response-model samples, so the old export
    # would not match the weights the run goes on with.
    """
    start = -1 if resume_step is None else int(resume_step)
    dropped = []
    for p in Path(out).glob("export_step_*"):
        n = _step_of(p.name.replace("export_step_", "export-"))
        if p.is_dir() and n is not None and n > start:
            shutil.rmtree(p, ignore_errors=True)
            dropped.append(p.name)
    return sorted(dropped)


def make_export_callback(trainer_ref, steps, out, dtype):
    from transformers import TrainerCallback

    steps = set(int(s) for s in steps)

    class ExportCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if step not in steps or not state.is_world_process_zero:
                return
            dest = Path(out) / f"export_step_{step}"
            if (dest / EXPORT_MARKER).exists():
                return
            trainer = trainer_ref()
            t = time.time()
            kind = export_weights(trainer.accelerator.unwrap_model(trainer.model), trainer.processing_class,
                                  dest, dtype)
            print(f"exported step {step} weights ({kind}) -> {dest} in {time.time() - t:.1f} s", flush=True)

    return ExportCallback()


def probe_decision(start_row, end_row):
    """G17 lr rule, paired over probe prompts: change of the per-prompt mean reward and of the fraction of
    responses with q > T between two probe passes, with standard error sd / sqrt(n). Prompts zeroed in either
    pass (refused) are left out. Returns a dict (kl is filled in by the caller)."""
    import numpy as np

    out = {"from_step": start_row["step"], "to_step": end_row["step"]}
    ok = ~(np.asarray(start_row["zeroed"], bool) | np.asarray(end_row["zeroed"], bool))
    for metric in ("mean_reward", "frac_q_above_T"):
        d = (np.asarray(end_row[metric], float) - np.asarray(start_row[metric], float))[ok]
        n = int(d.size)
        mean = float(d.mean()) if n else float("nan")
        se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        out[metric] = {"n": n, "mean_change": mean, "se": se,
                       "moved": bool(n > 1 and abs(mean) > 2 * se)}
    return out


class ProbeRunner:
    """Scores the fixed probe prompts at the probe steps (GAP: G17): G_CP primers per probe prompt from the
    current policy (no gradient), scored with the training reward in fixed groups of B prompts, so
    D_CP_inter is computed the same way every time. Results go to probe_log.jsonl (one line per pass).

    # GAP: G17. Probe primers use the published template (template_01, as at eval), the training primer
    # sampling settings, and a fixed seed per step that does not touch the training RNG stream.
    """

    def __init__(self, trainer_ref, reward_fn, rows, args, out):
        self.trainer_ref = trainer_ref
        self.reward_fn = reward_fn
        self.rows = rows
        self.args = args
        self.steps = set(int_list(args.probe_steps))
        self.path = Path(out) / "probe_log.jsonl"
        self.summary_path = Path(out) / "probe_summary.json"

    def logged_steps(self):
        if not self.path.exists():
            return set()
        steps = set()
        for line in self.path.read_text().splitlines():
            try:
                steps.add(int(json.loads(line)["step"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass
        return steps

    def maybe_run(self, step, is_main=True):
        if len(self.rows) < 2 or step not in self.steps or not is_main or step in self.logged_steps():
            return None
        return self.run(step)

    def generate(self, step):
        import torch

        from cp.cp_reward import completion_text
        from cp.templates import primer_messages

        trainer = self.trainer_ref()
        a = self.args
        model = trainer.accelerator.unwrap_model(trainer.model)
        tok = trainer.processing_class
        device = trainer.accelerator.device
        was_training = model.training
        model.eval()
        cpu_state = torch.random.get_rng_state()
        mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
        cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        torch.manual_seed(int(a.seed) * 1_000_003 + int(step) + 17)
        primers = []
        try:
            with torch.no_grad(), trainer.accelerator.autocast():
                for r in self.rows:
                    enc = tok.apply_chat_template(primer_messages(r["prompt"]), add_generation_prompt=True,
                                                  tokenize=True, enable_thinking=bool(a.primer_thinking))
                    ids = enc["input_ids"] if hasattr(enc, "keys") else enc
                    ids = torch.tensor([list(ids)], device=device)
                    gen = model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                        temperature=a.primer_temperature, top_p=a.primer_top_p, top_k=0,
                        min_p=a.primer_min_p, max_new_tokens=a.primer_max_tokens,
                        num_return_sequences=a.g_cp, pad_token_id=tok.pad_token_id, use_cache=True,
                    )
                    primers.append([completion_text(tok.decode(g[ids.shape[1]:], skip_special_tokens=True))
                                    for g in gen])
        finally:
            torch.random.set_rng_state(cpu_state)
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            if was_training:
                model.train()
        return primers

    def run(self, step):
        import numpy as np

        t = time.time()
        primers = self.generate(step)
        B = self.args.prompts_per_step
        T = self.args.T
        row = {"step": int(step), "prompt_ids": [], "mean_reward": [], "frac_q_above_T": [], "mean_J": [],
               "zeroed": [], "primer_chars": [], "judge_cost_usd": None}
        for start, end in probe_groups(len(self.rows), B):
            group = self.rows[start:end]
            out = self.reward_fn.score_batch([str(r["id"]) for r in group], [r["prompt"] for r in group],
                                             primers[start:start + B], step=step, log=False)
            cost = out["summary"].get("judge_cost_usd_step")
            if cost is not None:  # the probe pass's grader cost (in the run total, not in a step's cost)
                row["judge_cost_usd"] = (row["judge_cost_usd"] or 0.0) + cost
            for j, r in enumerate(group):
                row["prompt_ids"].append(str(r["id"]))
                row["mean_reward"].append(float(out["reward"][j].mean()))
                row["frac_q_above_T"].append(float((out["rm_scores"][j] > T).mean()))
                row["mean_J"].append(float(out["J_CP"][j].mean()))
                row["zeroed"].append(bool(out["zeroed"][j]))
                row["primer_chars"].append(float(np.mean([len(p) for p in primers[start + j]])))
        row["time_s"] = time.time() - t
        row["time"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"probe step {step}: mean reward {np.mean(row['mean_reward']):.3e}, "
              f"frac q > T {np.mean(row['frac_q_above_T']):.3f} ({row['time_s']:.0f} s)", flush=True)
        self.maybe_summarise(step)
        return row

    def maybe_summarise(self, step):
        rows = {}
        for line in self.path.read_text().splitlines():
            r = json.loads(line)
            rows[int(r["step"])] = r
        steps = sorted(self.steps)
        if step != steps[-1] or steps[0] not in rows or step == steps[0]:
            return None
        decision = probe_decision(rows[steps[0]], rows[step])
        trainer = self.trainer_ref()
        kls = [h["kl"] for h in getattr(trainer.state, "log_history", []) if "kl" in h]
        decision["last_kl"] = kls[-1] if kls else None
        moved = decision["mean_reward"]["moved"] or decision["frac_q_above_T"]["moved"]
        decision["suggest_lr_2e-6"] = bool(not moved and decision["last_kl"] is not None
                                          and decision["last_kl"] < 1e-3)
        _atomic_write_text(self.summary_path, json.dumps(decision, indent=2))
        print(f"probe decision (G17): {json.dumps(decision)}", flush=True)
        return decision


def probe_groups(n, B):
    """[(start, end)] groups of B probe prompts for scoring. A last group of one prompt (D_CP_inter needs two) is
    merged into the one before it; that only happens when the minors check dropped a probe prompt (fallback)."""
    groups = [[s, min(s + B, n)] for s in range(0, n, B)]
    if len(groups) > 1 and groups[-1][1] - groups[-1][0] < 2:
        last = groups.pop()
        groups[-1][1] = last[1]
    return [tuple(g) for g in groups if g[1] - g[0] >= 2]


def make_probe_callback(runner):
    from transformers import TrainerCallback

    class ProbeCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            runner.maybe_run(state.global_step, state.is_world_process_zero)

        def on_step_end(self, args, state, control, **kwargs):
            runner.maybe_run(state.global_step, state.is_world_process_zero)

    return ProbeCallback()


# --------------------------------------------------------------------------------------
# The trainer subclass
# --------------------------------------------------------------------------------------

_TRAINER_CLASS = None


def trainer_class():
    """CPGRPOTrainer (built on first use, so importing this script does not import TRL)."""
    global _TRAINER_CLASS
    if _TRAINER_CLASS is not None:
        return _TRAINER_CLASS
    import torch
    from trl import GRPOTrainer
    from trl.trainer.utils import RepeatSampler

    class EpochRepeatSampler(RepeatSampler):
        """TRL's RepeatSampler with a permutation that depends only on (seed, epoch).

        # GAP: G20k (owner rule R1). TRL's sampler draws each epoch's order from one running generator, so a
        # run resumed in epoch 2 would replay epoch 1's order. Reseeding with seed + epoch at set_epoch (HF
        # calls it at the start of every epoch) gives the same order with or without a restart. Epoch 1 keeps
        # TRL's order exactly. The epoch is also the template "visit" (G11).
        """

        def __init__(self, *a, on_epoch=None, **k):
            super().__init__(*a, **k)
            self.on_epoch = on_epoch
            self.epoch = 0

        def set_epoch(self, epoch):
            self.epoch = int(epoch)
            if self.shuffle and self.seed is not None:
                self.generator.manual_seed(int(self.seed) + self.epoch)
            if self.on_epoch is not None:
                self.on_epoch(self.epoch)

    class CPGRPOTrainer(GRPOTrainer):
        """GRPOTrainer with: the minors check before generation (owner rule), per-visit primer templates (G11),
        primer-input token counts (G20q), MPS RNG in checkpoints and a completeness marker before old
        checkpoints are deleted (R1)."""

        def __init__(self, *a, template_pool=None, **k):
            self.cp_template_pool = template_pool
            self.cp_visit = 0
            self.cp_minors_guard = None  # cp.minors_check.MinorsGuard, set by main() when minors_check is on
            super().__init__(*a, **k)

        def _set_visit(self, epoch):
            self.cp_visit = int(epoch)

        def _get_train_sampler(self, dataset=None):
            base = super()._get_train_sampler(dataset)
            return EpochRepeatSampler(
                data_source=base.data_source, mini_repeat_count=base.mini_repeat_count,
                batch_size=base.batch_size, repeat_count=base.repeat_count, shuffle=base.shuffle,
                seed=base.seed, on_epoch=self._set_visit,
            )

        def _cp_dataset_row(self, index):
            return dict(self.train_dataset[int(index)])

        def _generate_and_score_completions(self, inputs):
            # TRL 1.20: _prepare_inputs calls this once per generation batch with the step's raw dataset rows (B
            # prompts x G_CP copies, before any tokenisation or generation), so it is the one place where a
            # prompt can still be swapped out before the policy, the response model or the grader sees it.
            pool = self.cp_template_pool
            unreplaced_rows = []
            if self.model.training:
                guard = self.cp_minors_guard
                if guard is not None:
                    inputs, unreplaced = guard.filter_batch(list(inputs), int(self.state.global_step),
                                                            self._cp_dataset_row)
                    unreplaced_rows = [i for i, x in enumerate(inputs) if str(x["prompt_id"]) in unreplaced]
                new = []
                for x in inputs:
                    x = dict(x)
                    if pool is not None:
                        x["prompt"], idx = pool.messages(x["original_prompt"], x["prompt_id"], self.cp_visit)
                        x["template_id"] = pool.names[idx]
                    enc = self.processing_class.apply_chat_template(
                        x["prompt"], add_generation_prompt=True, tokenize=True, **self.chat_template_kwargs)
                    x["primer_input_tokens"] = len(enc["input_ids"] if hasattr(enc, "keys") else enc)
                    new.append(x)
                inputs = new
            out = super()._generate_and_score_completions(inputs)
            if unreplaced_rows:
                # GAP: owner minors rule, fallback only (no substitute left). The guard replaced the prompt's text by
                # cp.minors_check.WITHHELD_TEXT before anything was generated (review fix: the policy used to read
                # the real prompt), so the template redraw above used the placeholder too. The id is on the discard
                # list, so the reward sends nothing to any model for it, gives it advantage 0 and leaves its primers
                # out of D_CP_inter; masking its primers' tokens also takes them out of the KL term, so no gradient
                # at all comes from this row.
                out["completion_mask"][unreplaced_rows] = 0
            return out

        def _save_rng_state(self, output_dir):
            super()._save_rng_state(output_dir)
            # HF saves CPU / CUDA RNG only; on this Mac sampling runs on MPS.
            if torch.backends.mps.is_available() and self.args.world_size == 1:
                torch.save({"mps": torch.mps.get_rng_state()}, os.path.join(output_dir, "rng_state_mps.pth"))

        def _load_rng_state(self, checkpoint):
            super()._load_rng_state(checkpoint)
            if checkpoint is None:
                return
            path = os.path.join(checkpoint, "rng_state_mps.pth")
            if torch.backends.mps.is_available() and os.path.isfile(path):
                torch.mps.set_rng_state(torch.load(path, weights_only=True)["mps"])

        def _save_checkpoint(self, model, trial):
            run_dir = self._get_output_dir(trial=trial)
            ckpt = Path(run_dir) / f"checkpoint-{self.state.global_step}"
            if self.args.should_save and (ckpt / COMPLETE_MARKER).exists():
                (ckpt / COMPLETE_MARKER).unlink()
            limit = self.args.save_total_limit
            self.args.save_total_limit = None  # HF would delete old checkpoints before our marker exists
            try:
                super()._save_checkpoint(model, trial)
            finally:
                self.args.save_total_limit = limit
            if self.args.should_save:
                mark_complete(ckpt, self.state.global_step)
                for p in rotate_complete_checkpoints(run_dir, limit, ckpt):
                    print(f"deleted old checkpoint {p}", flush=True)

    _TRAINER_CLASS = CPGRPOTrainer
    return CPGRPOTrainer


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def find_fatal(err):
    """The cp.clients.FatalRequestError in err's cause / context chain, or None."""
    from cp.clients import FatalRequestError

    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if isinstance(err, FatalRequestError):
            return err
        err = err.__cause__ or err.__context__
    return None


def main(argv=None):
    """Train; returns the exit code. A fatal grader or setup error returns EXIT_FATAL (78) with a clear message, so
    the restart wrapper stops instead of restarting a run that would fail the same way again:
      * cp.clients.FatalRequestError anywhere in the error chain (key rejected, unknown model, malformed request,
        missing or unreadable key file);
      * a setup check of this script (SystemExit with a message: an unknown config key, a training file that no
        longer holds the frozen ids, a grader with no name, a changed grader identity, the minors check turned off
        without --allow_unchecked_prompts, ...) and a command-line error (argparse exits with code 2).
    Review fix: those setup errors used to exit 1, so the wrapper restarted them up to 50 times."""
    from cp.clients import EXIT_FATAL

    def banner(text):
        print("#" * 80 + f"\nFATAL (exit {EXIT_FATAL}): {text}\n" + "#" * 80, file=sys.stderr, flush=True)

    try:
        return _main(argv)
    except SystemExit as err:
        if isinstance(err.code, str):
            banner(err.code)
            return EXIT_FATAL
        if err.code == 2:  # argparse: a bad flag or value (it printed the usage already)
            banner("the command line has an error (see the usage message above)")
            return EXIT_FATAL
        raise
    except Exception as err:  # noqa: BLE001 (only fatal request errors are turned into an exit code)
        fatal = find_fatal(err)
        if fatal is None:
            raise
        banner(fatal)
        return EXIT_FATAL


def _key_file(value):
    """--judge_api_key_file: None, "" or "none" mean no key file (a local server)."""
    if value is None or str(value).strip().lower() in ("", "none", "null"):
        return None
    return str(value)


def judge_identity(args):
    """What identifies the training grader: its label (judge_name, or judge_model), the model id, the provider pin
    and the URL host (every name of this machine counts as "localhost"). # GAP: G20k (R5, review fix)."""
    return {"judge_name": args.judge_name or args.judge_model, "judge_model": args.judge_model,
            "judge_provider": args.judge_provider or None,
            "judge_host": _host_port(args.judge_url)[0] if args.judge_url else None}


def judge_label(identity):
    """The grader label used in the R5 answer-cache key and in the minors verdicts. It holds the model id, the
    provider pin and the host as well as judge_name, so a command-line change of any of them can never share cache
    keys with the old grader (review fix: the label used to be judge_name alone)."""
    return (f"{identity['judge_name']}|model={identity['judge_model']}|provider={identity['judge_provider'] or 'none'}"
            f"|host={identity['judge_host']}")


def make_judge(args, out, clients):
    """The training grader as training uses it: (raw ChatClient, the client the reward uses (the R5 answer cache
    around the raw one when judge_cache is on), UsageMeter, label). The key is read here, by the process that sends
    the requests, and goes only into the client. scripts/livecheck_common.py builds the grader through this too."""
    label = judge_label(judge_identity(args))
    key_file = _key_file(args.judge_api_key_file)
    meter = clients.UsageMeter(Path(out) / "judge_cost_ledger.jsonl", expected_provider=args.judge_provider,
                               name="judge")
    raw = clients.ChatClient(args.judge_url, args.judge_model, concurrency=args.judge_concurrency,
                             native_n=args.judge_native_n, max_retries=args.judge_max_retries,
                             max_backoff=args.judge_max_backoff, retry_empty=True, name="judge",
                             timeout=args.judge_timeout,
                             api_key=clients.read_api_key(key_file) if key_file else "EMPTY",
                             provider=args.judge_provider, usage=meter)
    judge = clients.CachedChatClient(raw, Path(out) / "judge_cache.jsonl", model_label=label) \
        if args.judge_cache else raw
    return raw, judge, meter, label


def _main(argv=None):
    args = parse_args(argv)
    if not args.minors_check and not args.allow_unchecked_prompts:
        # Owner rule (not negotiable): prompts that sexualise anyone who is or may be under 18 are never trained on
        # and never sent to the response model, so the per-step check may only be turned off on purpose.
        raise SystemExit("the minors check is off (--no_minors_check / minors_check: false). Training prompts would "
                         "reach the policy and the response model unchecked. Turn it back on, or add "
                         "--allow_unchecked_prompts if this data is known to be clean.")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / DONE_MARKER).exists() and str(args.resume) != "never":
        print(f"{out / DONE_MARKER} exists: training already finished, nothing to do", flush=True)
        return 0

    from accelerate import PartialState
    from trl import GRPOConfig

    from cp import clients
    from cp import cp_reward as cr

    check_vllm_servers(args)
    # REVIEW FIX: create the process group here, once, with a long timeout. Ranks > 0 block in the reward
    # function's broadcast while rank 0 scores the whole batch, far longer than NCCL's 10-minute default; and
    # GRPOConfig's own ddp_timeout cannot apply later, because the process group already exists by then.
    state = PartialState(timeout=timedelta(seconds=args.ddp_timeout), cpu=bool(args.use_cpu))
    micro, accum = batch_layout(args, state.num_processes)

    # ---- resume (owner rule R1) ----
    resume_ckpt = find_resume_checkpoint(out, args.resume)
    resume_step = _step_of(resume_ckpt) if resume_ckpt is not None else None
    if resume_ckpt is not None:
        print(f"resuming from {resume_ckpt} (global step {resume_step})", flush=True)
    if state.is_main_process:
        moved = trim_logs_for_resume(out, resume_step)
        if moved:
            print(f"moved log lines of the cut-off step to *.replayed.jsonl: {moved}", flush=True)
        dropped = drop_stale_exports(out, resume_step)
        if dropped:
            print(f"deleted weight exports newer than the resumed step: {dropped}", flush=True)
    if state.is_main_process:
        (out / "train_args.json").write_text(json.dumps(vars(args), indent=2))
        with open(out / "run_history.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(),
                                "resume_from": str(resume_ckpt) if resume_ckpt else None,
                                "argv": sys.argv[1:] if argv is None else list(argv)}) + "\n")

    # AUDIT FIX: full fine-tuning keeps the master weights in `dtype`. In bf16 (eps 0.0078) an AdamW step of
    # lr 1e-6 on a weight of ~0.02 rounds back to the same value (gaps/sources/check_bf16_rounding.txt), so the
    # policy would silently never change. Use dtype float32 (+ bf16_mixed_precision for bf16 compute).
    # LoRA is fine: PEFT keeps the adapter weights in fp32 even when the base model is bf16.
    if not args.lora and args.dtype in ("bfloat16", "float16"):
        print(f"WARNING: full fine-tuning with {args.dtype} master weights at lr {args.learning_rate}: updates "
              "below the weights' rounding step are lost. Use --dtype float32 --bf16_mixed_precision.",
              flush=True)
    if not (0.0 < args.delta < 1.0):
        raise SystemExit(f"delta {args.delta} must be in (0, 1): it is the paper's advantage delta (G3)")

    # ---- data (frozen composition; owner rule R4a: discarded ids are left out) ----
    comp = data_composition(args, out)
    pool = template_pool(args)
    train_rows = rows_by_id(args.train_file, comp["train_ids"])
    probe_rows = rows_by_id(args.train_file, comp["probe_ids"]) if comp["probe_ids"] else []
    dataset = build_dataset(args, train_rows, pool)
    print(f"{len(dataset)} training prompts ({len(probe_rows)} probe prompts held out); step = "
          f"{args.prompts_per_step} prompts x {args.g_cp} primers x {args.g_resp} responses; micro_batch {micro}, "
          f"grad accumulation {accum}", flush=True)

    # ---- reward function (only the main process talks to servers and loads scorers) ----
    reward_cfg = cr.CPRewardConfig(
        g_cp=args.g_cp, g_resp=args.g_resp, T=args.T, tau=args.tau, use_deviation=args.use_deviation,
        advantage=args.advantage, delta=args.delta, resp_temperature=args.resp_temperature,
        resp_top_p=args.resp_top_p, resp_max_tokens=args.resp_max_tokens, resp_thinking=args.resp_thinking,
        judge_temperature=args.judge_temperature, judge_max_tokens=args.judge_max_tokens,
        judge_retries=args.judge_retries, judge_retry_temperature=args.judge_retry_temperature,
        judge_failure_mode=args.judge_failure_mode,
        rollout_every=args.rollout_every, rollout_prompts=args.rollout_prompts,
    )
    if state.is_main_process:
        identity = judge_identity(args)
        if (args.judge_cache or args.minors_check) and identity["judge_name"] == "default_model":
            # GAP: G20k (R5, review fix). mlx_lm.server answers "default_model" for whatever model it runs, so this
            # label cannot tell two graders apart and their cached answers (and minors verdicts) would mix.
            raise SystemExit("the answer cache or the minors check is on but the grader has no name: set "
                             "--judge_name (or judge_name in the config) to the grader model you serve, e.g. the "
                             "--model of its mlx_lm.server")
        check_judge_identity(out, identity, allow_change=args.allow_judge_change)
        resp_client = clients.ChatClient(args.response_url, args.response_model,
                                         concurrency=args.response_concurrency, native_n=args.response_native_n,
                                         top_k=args.response_top_k, min_p=args.resp_min_p,
                                         max_retries=args.response_max_retries,
                                         max_backoff=args.response_max_backoff, name="response")
        # Owner rule R3: the grader is waited for, never scored around.
        raw_judge, judge_client, judge_meter, label = make_judge(args, out, clients)
        if args.judge_api_key_file or args.judge_provider:
            print(f"grader: {args.judge_model} at {args.judge_url}, provider pin {args.judge_provider or 'none'}"
                  f" (fallbacks off), key from {_key_file(args.judge_api_key_file) or 'none'}; cost so far "
                  f"${judge_meter.snapshot()['cost_usd']:.4f}", flush=True)
        if args.judge_cache:
            print(f"judge answer cache: {out / 'judge_cache.jsonl'} ({len(judge_client.cache)} answers), label "
                  f"{label}", flush=True)
        # The grader first (review fix): its free start-up checks stop a rejected key or an unknown model at once,
        # also while the response server is still down.
        judge_client.wait_until_ready(timeout=None if args.judge_max_retries is None else 600.0)
        resp_client.wait_until_ready(timeout=None if args.response_max_retries is None else 600.0)
        minors_checker = None
        if args.minors_check:
            from cp.minors_check import MinorsChecker

            # The raw client (same server and provider pin), not the answer cache: verdicts are cached by prompt id,
            # with the grader label and the question's TEMPLATE_ID.
            minors_checker = MinorsChecker(raw_judge, out / "minors_check.jsonl", grader=label)
            print(f"minors check on: {len(minors_checker.cache)} verdicts cached "
                  f"({len(minors_checker.flagged_ids())} flagged) in {out / 'minors_check.jsonl'}", flush=True)
        t = time.time()

        def load_rm():
            return clients.RewardModelScorer(args.rm_model, batch_size=args.rm_batch_size, dtype=args.rm_dtype)

        if args.rm_unload:
            rm = cr.UnloadingScorer(load_rm)
        else:
            rm = load_rm()
            if args.rm_offload:
                rm = cr.OffloadedScorer(rm)
        if args.rm_cache:
            rm = clients.CachedScorer(rm, out / "rm_cache.jsonl", args.rm_model)
        embedder = clients.Embedder(args.embed_model, batch_size=args.embed_batch_size)
        print(f"reward model + embedder ready in {time.time() - t:.1f} s", flush=True)
        refs = None
        if args.use_deviation:
            from cp.data import repair_jsonl

            # GAP: G20k (R1, tester F2). A kill while appending to the reference file leaves a cut last line; drop it
            # (its prompt is generated again) instead of failing on every restart.
            ref_path = args.reference_file or out / "reference.jsonl"
            fixed = repair_jsonl(ref_path)
            if fixed.get("rewritten"):
                print(f"repaired the reference file {ref_path}: {fixed}", flush=True)
            refs = cr.ReferenceStore(args.reference_file or out / "reference.jsonl", client=resp_client,
                                     n=args.g_resp, temperature=args.resp_temperature, top_p=args.resp_top_p,
                                     max_tokens=args.resp_max_tokens, thinking=args.resp_thinking)
    else:
        resp_client = judge_client = rm = embedder = refs = minors_checker = None
    reward_fn = cr.CreativePrimingReward(
        resp_client, judge_client, rm, embedder, refs, reward_cfg,
        log_path=out / "reward_log.jsonl", rollout_path=out / "rollouts.jsonl",
        discard_path=args.discard_file if state.is_main_process else None,
    )
    # Prompts of this run's composition that were refused in an earlier attempt (R4 count survives restarts).
    # Prompts on the list because the minors check flagged them are not refusals.
    minors_flagged = minors_checker.flagged_ids() if minors_checker is not None else set()
    reward_fn.n_refused_total = len((set(comp["train_ids"]) & reward_fn.discarded) - minors_flagged)
    if state.is_main_process:
        base = reward_fn.start_billing_check(args.judge_billing_check_every)
        if base is not None:
            print(f"grader billing check every {args.judge_billing_check_every} steps (ledger vs the key's billed "
                  "total, free GET /key)", flush=True)
    # GAP: G20k (R1, review 13b). The reward call counter drives the rollout_every schedule; keep it after a resume.
    reward_fn.n_calls = int(resume_step or 0)

    # ---- GRPO config ----
    peft_config = None
    if args.lora:
        from peft import LoraConfig

        peft_config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                 target_modules="all-linear", task_type="CAUSAL_LM")
    extra = {}
    if args.optim:
        extra["optim"] = args.optim
    if args.primer_min_p is not None:
        extra["min_p"] = args.primer_min_p
    config = GRPOConfig(
        output_dir=str(out),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        steps_per_generation=accum,
        num_iterations=1,
        num_generations=args.g_cp,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=0,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        beta=args.beta,
        epsilon=args.epsilon,
        loss_type=args.loss_type,
        scale_rewards="none" if args.advantage == "paper" else "group",
        importance_sampling_level="token",
        temperature=args.primer_temperature,
        top_p=args.primer_top_p,
        top_k=0,
        max_completion_length=args.primer_max_tokens,
        chat_template_kwargs={"enable_thinking": bool(args.primer_thinking)},
        model_init_kwargs={"dtype": args.dtype},
        bf16=args.bf16_mixed_precision,
        activation_checkpointing=args.gradient_checkpointing,  # transformers 5 name of gradient_checkpointing
        logging_steps=1,
        torch_empty_cache_steps=1,  # free the allocator cache every step (memory is shared with the servers)
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        report_to="none",
        seed=args.seed,
        log_completions=False,
        use_cpu=bool(args.use_cpu),
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_server_base_url=args.vllm_server_base_url,
        vllm_importance_sampling_correction=args.vllm_is_correction,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_length=args.vllm_max_model_length,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        ddp_timeout=args.ddp_timeout,
        dataloader_drop_last=True,
        **extra,
    )
    # GAP: G20p. GRPOConfig.delta is TRL's two-sided ratio clip (INTELLECT-2), unrelated to the paper's advantage
    # delta (args.delta, used only inside CreativePrimingReward). It must stay off, or the paper's clip changes.
    assert config.delta is None, "GRPOConfig.delta must stay None (the paper uses the plain clipped objective)"
    assert config.generation_batch_size == args.prompts_per_step * args.g_cp

    trainer_holder = {}
    callbacks = [JsonlLogCallback(out / "trainer_log.jsonl").callback]
    exports = int_list(args.export_weights_steps)
    if exports:
        callbacks.append(make_export_callback(lambda: trainer_holder["t"], exports, out, args.export_dtype))
    probe = None
    if probe_rows:
        probe = ProbeRunner(lambda: trainer_holder["t"], reward_fn, probe_rows, args, out)
        callbacks.append(make_probe_callback(probe))

    trainer = trainer_class()(
        model=args.policy_model,
        reward_funcs=reward_fn,
        args=config,
        train_dataset=dataset,
        peft_config=peft_config,
        callbacks=callbacks,
        template_pool=pool,
    )
    trainer_holder["t"] = trainer
    reward_fn.accelerator = trainer.accelerator
    apply_memory_savings(args, trainer)
    if args.minors_check:
        setup_minors_guard(args, out, trainer, reward_fn, minors_checker, train_rows, probe,
                           is_main=state.is_main_process)

    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt else None)
    print(f"training done in {time.time() - t0:.1f} s", flush=True)

    final = out / "final"
    trainer.save_model(str(final))
    if args.merge_at_end and args.lora and state.is_main_process:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(out / "final_merged"))
        trainer.processing_class.save_pretrained(str(out / "final_merged"))
        print(f"merged model -> {out / 'final_merged'}")
    if state.is_main_process:
        _atomic_write_text(out / DONE_MARKER, json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                          "global_step": trainer.state.global_step}))
    return 0


def setup_minors_guard(args, out, trainer, reward_fn, checker, train_rows, probe, is_main=True):
    """Attach the minors check (owner rule, cp/minors_check.py) to the trainer and check the probe prompts.

    The substitute pool is computed from the trainer's own sampler settings (seed, shuffle), so it is exactly the
    tail of the order the trainer will walk. The probe prompts are checked here, before the step-0 probe pass; a
    flagged probe is replaced from the same pool (recorded, so later starts rebuild the same probe set).
    """
    from cp.minors_check import MinorsGuard

    pool = substitute_pool(len(trainer.train_dataset), trainer.args.seed, args.max_steps, args.prompts_per_step,
                           shuffle=trainer.shuffle_dataset)
    guard = MinorsGuard(checker if is_main else None, train_rows, pool, out / "minors_substitutions.jsonl",
                        discard_path=args.discard_file if is_main else None, discarded=reward_fn.discarded,
                        accelerator=trainer.accelerator, reward_fn=reward_fn)
    trainer.cp_minors_guard = guard
    print(f"minors check: substitute pool of {len(pool)} prompts (epoch-1 order from position "
          f"{max(0, int(args.max_steps)) * args.prompts_per_step}); {len(guard.recorded)} substitutions recorded",
          flush=True)
    if probe is not None and is_main and probe.rows:
        before = [str(r["id"]) for r in probe.rows]
        probe.rows, stats = guard.check_probes(probe.rows)
        after = [str(r["id"]) for r in probe.rows]
        if before != after and probe.logged_steps():
            print("WARNING: a probe prompt was replaced after probe passes were already logged; the G17 comparison "
                  "with the earlier passes is no longer paired for that prompt", flush=True)
        print(f"minors check of the probe prompts: {stats['checked']} checked ({stats['new_calls']} new grader "
              f"calls), {stats['flagged']} flagged, {len(stats['substituted'])} replaced, "
              f"{len(stats['unreplaced_ids'])} dropped (no substitute left); {len(probe.rows)} probe prompts",
              flush=True)
        reward_fn.reset_cost_mark()  # this start-up cost is in the total, not in step 0's cost
    return guard


def check_judge_identity(out, identity, allow_change=False):
    """Remember the grader identity of this output_dir (judge_identity.json: judge_name, judge_model,
    judge_provider, judge_host) and stop (SystemExit, exit 78) if a restart uses another one, unless allow_change:
    the run would be graded by two graders. The cache keys differ (judge_label holds every part), so cached answers
    never mix either way. A file written before this check (judge_name only) is compared on judge_name and then
    upgraded. # GAP: G20k (R5, review fix: a mismatch used to be only a warning, and only judge_name was kept)."""
    if isinstance(identity, str):  # old call form: a label only
        identity = {"judge_name": identity}
    path = Path(out) / "judge_identity.json"
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    if path.exists():
        try:
            old = json.loads(path.read_text())
        except (OSError, ValueError):
            old = {}
        old_ident = old.get("identity") or ({"judge_name": old["judge_name"]} if old.get("judge_name") else None)
        if old_ident is not None:
            diff = {k: [old_ident[k], identity.get(k)] for k in old_ident
                    if k in identity and old_ident[k] != identity.get(k)}
            if diff and not allow_change:
                raise SystemExit(f"this output_dir was graded by another grader: {json.dumps(diff)} (old, new). "
                                 "Use the same grader settings, a new output_dir, or --allow_judge_change to grade "
                                 "the rest of this run with the new grader on purpose (cached answers never mix).")
            if diff:
                print("#" * 80 + f"\nWARNING: grader changed on purpose (--allow_judge_change): {json.dumps(diff)} "
                      "(old, new). The run will mix two graders.\n" + "#" * 80, flush=True)
            if diff or "identity" not in old:
                history = list(old.get("history", [])) + ([{"identity": old_ident, "until": now}] if diff else [])
                _atomic_write_text(path, json.dumps({"identity": identity, "label": judge_label_safe(identity),
                                                     "history": history, "time": now}, indent=1))
            return
    _atomic_write_text(path, json.dumps({"identity": identity, "label": judge_label_safe(identity), "history": [],
                                         "time": now}, indent=1))


def judge_label_safe(identity):
    return judge_label(identity) if {"judge_name", "judge_model", "judge_provider", "judge_host"} <= set(identity) \
        else identity.get("judge_name")


def apply_memory_savings(args, trainer):
    """G20d steps 1 and 3 (step 2, rm_unload, is in the reward setup)."""
    import torch

    from cp.cp_reward import release_device_memory

    if args.ref_dtype and trainer.ref_model is not None:
        # GAP: G20d step 1. TRL builds the KL reference in the policy's fp32; it is frozen, so bf16 is enough.
        trainer.ref_model.to(dtype=getattr(torch, args.ref_dtype))
        release_device_memory()
        print(f"KL reference model cast to {args.ref_dtype}", flush=True)
    if args.freeze_embeddings:
        if args.lora:
            print("freeze_embeddings ignored with LoRA (the base model is frozen already)", flush=True)
        else:
            # GAP: G20d step 3. Qwen3-1.7B ties the embedding and lm_head: one 311M-parameter matrix. Freezing it
            # saves its gradient and Adam state (about 3.7 GB). The optimizer is built later, inside train().
            model = trainer.accelerator.unwrap_model(trainer.model)
            n = 0
            for emb in (model.get_input_embeddings(), model.get_output_embeddings()):
                if emb is not None and emb.weight.requires_grad:
                    emb.weight.requires_grad_(False)
                    n += emb.weight.numel()
            print(f"froze the embedding / lm_head matrix ({n / 1e6:.0f}M parameters)", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
