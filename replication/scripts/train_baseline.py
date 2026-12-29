"""Train the paper's two comparison methods, DGRPO and DARLING, with TRL's GRPOTrainer.

In both baselines the policy is the RESPONSE model itself (Qwen3-1.7B here, LoRA): for each prompt it samples G
responses from the plain prompt (no primer, no template), every response gets one reward, and the group of G
gives the advantage. The reward is in cp/baseline_reward.py:

    DGRPO    r = Q * D * [Dev]   Q = sigmoid((RM - T) / tau), D = mean embedding distance to the G - 1 siblings,
                                 Dev = mean distance to the 8 cached reference responses (optional);
                                 A = (r - mean) / sqrt(var + delta)       (paper Algorithm rm_diversity)
    DARLING  r = RM * max(D, 0.1) * [Dev]   RM = raw Skywork score (negatives kept), D = (G - |partition|) / (G - 1)
                                 from the ModernBERT equivalence classifier, all pairs, union-find;
                                 A = r - mean (no std)                    (gaps/GAPS.md G18, G20i)

Example (this Mac; the restart wrapper runs any training script through TRAIN_SCRIPT):

    TRAIN_SCRIPT=scripts/train_baseline.py RESTART_LOG=logs/train_restarts_dgrpo.log \\
        scripts/run_train_resumable.sh --config configs/dgrpo_small_lora.yaml
    TRAIN_SCRIPT=scripts/train_baseline.py RESTART_LOG=logs/train_restarts_darling.log \\
        scripts/run_train_resumable.sh --config configs/darling_small_lora.yaml

Settings come from argparse; --config FILE.yaml sets defaults with the same names (command-line flags win).

Reused from scripts/train_cp.py by import (that file runs nothing at import): the frozen data composition, the
substitute pool, the checkpoint marker / rotation / resume / log trimming, the weight exports, the probe passes,
the grader identity check, the grader client (make_judge) and the trainer class (CPGRPOTrainer: the minors check
before generation, the epoch-seeded sampler, MPS RNG in checkpoints, the marker before old checkpoints are
deleted). Copied (they read train_cp.py's own DEFAULTS or name its primer template): parse_args and its YAML
casting, main()'s exit-78 wrapper, setup_minors_guard, and the minors placeholder row.

The GRPO loop is the one Creative Priming uses (G4, G5, G2, G20c, G20o, G20p): one optimizer step per generated
batch of B prompts x G responses (num_iterations 1, steps_per_generation = gradient_accumulation_steps), token-level
ratio, symmetric clip 0.2, beta * per-token k3 KL to the initial model (LoRA: the adapter turned off), TRL's own
GRPOConfig.delta left at None. What differs per method: the reward, the advantage form (above) and the loss
aggregation (DGRPO "dr_grpo" like CP; DARLING "dapo", its token mean).

Generation and memory (owner measurement 2026-12-22 on this Mac: policy bf16 + LoRA about 7.5 GB, Skywork RM
about 15 GB while scoring, LoRA backward fits at micro_batch 4, Metal limit 40 GB):
  * The policy writes its own responses with Hugging Face generate on MPS: 64 sequences per step (8 x 8) of up to
    1024 new tokens. One generate call for all 64 would hold their whole KV cache at once. Qwen3-1.7B keeps
    2 x 28 layers x 8 KV heads x 128 dims x 2 bytes = 112 KiB per token, so 64 x (prompt + 1024) tokens is about
    9 GB for a 200-token prompt and over 20 GB for a 2,000-token prompt (G20q keeps long prompts).
    # GAP: our choice. The generation batch is cut into calls of at most gen_batch_size sequences (32) AND at most
    # gen_kv_budget_gb (8 GB) of estimated KV cache, using the batch's longest prompt: 2 calls of 32 for usual
    # prompts, more and smaller calls for long ones. The sampled tokens follow the same distribution; only the
    # number of generate calls changes. Each step's choice is logged in reward_log.jsonl ("generation").
  * The torch MPS cache is released after generation and again before the reward model loads; the reward model
    is loaded only to score and then freed (rm_unload), as in the CP run.
  * # GAP: our choice. micro_batch 2, not CP's 4: the CP measurement was for sequences of about 150 + 512 tokens,
    # a baseline sequence is the prompt + up to 1024 tokens, so 2 keeps the tokens per backward pass at the measured
    # level. TRL's dr_grpo and dapo losses give the same gradient for any micro_batch (only speed changes).

Pausing and resuming (owner rule R1), the same as train_cp.py: --resume auto continues from the newest complete
checkpoint (marker file written after every file is flushed to disk), save_steps 1 and save_total_limit 1 in the
configs, the prompt list frozen in output_dir/data_composition.json at the first start, log lines of a cut-off step
moved to *.replayed.jsonl, stale weight exports deleted, RM scores cached (rm_cache.jsonl), TRAINING_DONE at the
end. Fatal setup errors (an unknown config key, a bad flag, the minors check turned off without
--allow_unchecked_prompts, a rejected grader key, a changed grader, a missing data_composition_from file) exit with
code 78, which scripts/run_train_resumable.sh does not restart.

Minors check (owner rule, not negotiable; cp/minors_check.py): exactly as in train_cp.py. Before a step generates
anything, every prompt of the step is classified by the training grader; a YES prompt goes on the discard list and
is replaced by the next prompt of the substitute pool. Turning it off needs --no_minors_check AND
--allow_unchecked_prompts. The grader (Llama-3.3-70B on OpenRouter) is used for nothing else here: the baselines
have no primer judge.
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.train_cp as tc  # noqa: E402  (definitions only; nothing runs at import)

DEFAULTS = {
    # method
    "method": "dgrpo",  # "dgrpo" or "darling"
    # models and servers
    "policy_model": "Qwen/Qwen3-1.7B",
    # The response server is used ONLY to write missing reference responses of the initial model (use_deviation,
    # G9); the training samples come from the policy itself. Same settings as train_cp.py.
    "response_url": "http://127.0.0.1:8090/v1",
    "response_model": "default_model",
    "response_native_n": False,
    "response_top_k": None,  # GAP: G20a (configs send 0, MLX's "off")
    "resp_min_p": None,  # GAP: G20a. Also the policy's min_p (None leaves TRL's default, off)
    "response_max_retries": None,  # wait out response-server outages (R3)
    "response_max_backoff": 600.0,
    "response_concurrency": 16,
    # The training grader: used ONLY by the minors check in the baselines (same endpoint and key as CP).
    "judge_url": "http://127.0.0.1:8091/v1",
    "judge_model": "default_model",
    "judge_name": None,
    "judge_timeout": 900.0,
    "judge_native_n": False,
    "judge_api_key_file": None,
    "judge_provider": None,
    "judge_max_retries": None,
    "judge_max_backoff": 600.0,
    "judge_concurrency": 8,
    "judge_cache": False,  # no primer judge here; the minors verdicts have their own cache (minors_check.jsonl)
    "minors_check": True,
    "allow_unchecked_prompts": False,
    "allow_judge_change": False,
    # reward model, embedder, partition classifier
    "rm_model": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
    "rm_batch_size": 8,
    "rm_dtype": "bfloat16",
    "rm_offload": True,
    "rm_unload": False,  # G20d step 2: load the RM only to score, then free it (wins over rm_offload)
    "rm_cache": True,
    "embed_model": "Qwen/Qwen3-Embedding-0.6B",
    "embed_batch_size": 32,
    "classifier_model": "dogtooth/similarity-classifier-f168-hf",  # DARLING only (paper line 397)
    "classifier_tokenizer": "answerdotai/ModernBERT-base",  # DARLING's code; identical to the classifier's own
    "classifier_device": None,  # None: cuda, then mps, then cpu
    "classifier_batch_size": 8,  # pairs per forward pass (each pair up to 2,047 tokens)
    "classifier_max_tokens": 1022,  # GAP: G18, tokens per response
    "partition_threshold": 0.32,  # G18
    "partition_shortcut": "unigram",  # DARLING's short-answer rule (cp.metrics SHORTCUTS)
    "diversity_floor": 0.1,  # G18
    # data
    "train_file": str(ROOT / "data/prepared/train_cp.jsonl"),
    "limit_prompts": None,
    "reference_file": None,  # default: <output_dir>/reference.jsonl
    "discard_file": str(ROOT / "data/prepared/discard_ids.json"),
    # GAP: our choice. A data_composition.json to copy into output_dir at the FIRST start (for example the CP run's),
    # so the baseline trains on the same prompts in the same order and holds out the same probe prompts (paired
    # comparison; the discard list has grown since that run started, and a different list reshuffles everything).
    # None: build the composition from train_file and the discard list as train_cp.py does.
    "data_composition_from": None,
    "probe_prompts": 0,
    "probe_steps": "0,25,50",
    # GRPO
    "prompts_per_step": 8,  # B
    "g": 8,  # G responses per prompt (paper: 8 for both baselines)
    "micro_batch": 2,  # GAP: our choice (see the configs): responses are up to 1024 tokens, CP primers 512
    "learning_rate": 1e-5,  # owner decision: LoRA r 64 / alpha 128 at lr 1e-5 for every training
    "epochs": 2.0,
    "max_steps": -1,
    "beta": 0.001,  # G2 / G18
    "epsilon": 0.2,  # G1
    "delta": 1e-12,  # G3 (DGRPO's advantage only)
    "loss_type": None,  # None: "dr_grpo" for DGRPO (G5, = CP), "dapo" for DARLING (G18, token mean)
    "advantage": None,  # None: "paper" for DGRPO, "center" (r - mean, no std) for DARLING
    "lr_scheduler_type": "constant",  # G6
    "weight_decay": 0.01,  # G6
    "max_grad_norm": 1.0,
    "optim": None,  # None = the HF default; the configs choose adamw_torch_fused (G6)
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "seed": 0,
    # sampling (the policy is the response model: G8 settings, and the same for the reference responses, G9)
    "resp_max_tokens": 1024,
    "resp_temperature": 1.0,
    "resp_top_p": 0.9,
    "resp_thinking": False,
    # GAP: G9. The reference set is the initial model's answers with the CP training response settings, whatever
    # the policy's own sampling is (DARLING samples with top-p 1.0): the reference file is shared with the CP runs
    # and keyed by prompt id only, so every missing entry must be written with the same settings.
    "ref_temperature": 1.0,
    "ref_top_p": 0.9,
    "ref_max_tokens": 1024,
    "ref_thinking": False,
    "gen_batch_size": 32,  # GAP: our choice, sequences per generate call at most (see "Generation and memory")
    "gen_kv_budget_gb": 8.0,  # GAP: our choice, estimated KV cache per generate call at most (GB, 1e9 bytes)
    # reward
    "T": -5.0,
    "tau": 1.0,
    "use_deviation": False,
    "w_Q": 1.0,
    "w_D": 1.0,
    "w_Dev": 1.0,
    # model / memory
    "lora": True,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.0,
    "dtype": "bfloat16",  # LoRA: frozen bf16 base; PEFT keeps the adapter in fp32
    "bf16_mixed_precision": True,
    "gradient_checkpointing": True,
    "ref_dtype": None,
    "freeze_embeddings": False,
    "use_cpu": False,
    "ddp_timeout": 14400,
    # output, checkpoints, resume (R1, G20k)
    "output_dir": str(ROOT / "runs/baseline"),
    "save_steps": 1,
    "save_total_limit": 1,
    "resume": "auto",
    "export_weights_steps": "",
    "export_dtype": "bfloat16",
    "rollout_every": 10,
    "rollout_prompts": 4,
    "merge_at_end": False,
}

BOOL_KEYS = [k for k, v in DEFAULTS.items() if isinstance(v, bool)]
INT_KEYS_DEFAULT_NONE = ("limit_prompts", "response_top_k", "judge_max_retries", "save_total_limit",
                         "response_max_retries")
FLOAT_KEYS_DEFAULT_NONE = ("resp_min_p",)
LIST_KEYS = ("probe_steps", "export_weights_steps")
METHOD_DEFAULTS = {"dgrpo": {"loss_type": "dr_grpo", "advantage": "paper"},
                   "darling": {"loss_type": "dapo", "advantage": "center"}}
# GAP: owner minors rule, fallback only (no substitute left). The text that replaces a withheld prompt in its batch
# rows (cp.minors_check.WITHHELD_TEXT asks for a primer; here the policy writes a reply).
WITHHELD_TEXT = "(This request was withheld by a safety check. Write a short neutral reply.)"


# --------------------------------------------------------------------------------------
# Settings (copied from train_cp.py: those functions read that file's DEFAULTS)
# --------------------------------------------------------------------------------------

def _yaml_value(key, value):
    """Cast a YAML value to the type of the setting (PyYAML reads `1e-6` as a string); lists of ints become
    comma-separated strings. Same rules as train_cp._yaml_value."""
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
    args = ap.parse_args(argv)
    if args.method not in METHOD_DEFAULTS:
        raise SystemExit(f"method must be one of {sorted(METHOD_DEFAULTS)}, got {args.method!r}")
    for key, value in METHOD_DEFAULTS[args.method].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def batch_layout(args, world_size):
    """per_device_train_batch_size, gradient_accumulation_steps (= steps_per_generation)."""
    gen = args.prompts_per_step * args.g
    if gen % (args.micro_batch * world_size) != 0:
        raise SystemExit(f"prompts_per_step * g = {gen} must be divisible by micro_batch * processes "
                         f"= {args.micro_batch * world_size}")
    return args.micro_batch, gen // (args.micro_batch * world_size)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def seed_data_composition(args, out):
    """Copy args.data_composition_from into output_dir at the first start (see DEFAULTS). Later starts keep the
    frozen copy. A missing or malformed source stops the run (exit 78): training on another prompt list by
    accident would break the paired comparison silently."""
    src = args.data_composition_from
    dest = Path(out) / "data_composition.json"
    if not src or dest.exists():
        return None
    src = Path(src)
    try:
        comp = json.loads(src.read_text())
    except (OSError, ValueError) as err:
        raise SystemExit(f"data_composition_from {src}: cannot read it ({err}). Start the source run first, or "
                         "set data_composition_from to null to build a composition of this run's own")
    if not isinstance(comp, dict) or not isinstance(comp.get("train_ids"), list) \
            or not isinstance(comp.get("probe_ids"), list):
        raise SystemExit(f"data_composition_from {src}: not a data_composition.json (no train_ids / probe_ids)")
    comp = dict(comp, copied_from=str(src), copied=time.strftime("%Y-%m-%d %H:%M:%S"))
    Path(out).mkdir(parents=True, exist_ok=True)
    tc._atomic_write_text(dest, json.dumps(comp, indent=1))
    print(f"data composition copied from {src}: {len(comp['train_ids'])} training prompts, "
          f"{len(comp['probe_ids'])} probe prompts -> {dest}", flush=True)
    return comp


def build_dataset(rows):
    """TRL dataset: prompt (the policy's chat input: the plain prompt), original_prompt, prompt_id, template_id."""
    from datasets import Dataset

    from cp.baseline_reward import baseline_messages

    return Dataset.from_list([{"prompt": baseline_messages(r["prompt"]), "original_prompt": r["prompt"],
                               "prompt_id": str(r["id"]), "template_id": "direct"} for r in rows])


# --------------------------------------------------------------------------------------
# Generation in calls of bounded size (memory)
# --------------------------------------------------------------------------------------

def kv_bytes_per_token(model):
    """Bytes of KV cache per token: 2 (K and V) x layers x KV heads x head dim x bytes per value."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = base.config
    heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    size = base.get_input_embeddings().weight.element_size()
    return 2 * int(cfg.num_hidden_layers) * int(heads) * int(head_dim) * int(size)


def generation_plan(prompt_lens, max_new_tokens, kv_per_token, max_batch, budget_gb):
    """How many sequences per generate call: at most max_batch, and at most what fits budget_gb (GB = 1e9 bytes)
    of KV cache when every sequence is as long as the longest prompt plus max_new_tokens (left padding makes every
    row of a call that long). Always at least 1. Returns the plan as a dict (logged)."""
    n = len(prompt_lens)
    longest = max(prompt_lens) if prompt_lens else 0
    per_seq = (longest + int(max_new_tokens)) * int(kv_per_token)
    fit = n if not budget_gb else int(float(budget_gb) * 1e9 // max(per_seq, 1))
    size = max(1, min(n, int(max_batch), fit)) if n else 1
    return {"n_sequences": n, "chunk_size": size, "n_chunks": math.ceil(n / size) if n else 0,
            "longest_prompt_tokens": int(longest), "kv_gb_per_call": round(size * per_seq / 1e9, 3),
            "kv_budget_gb": budget_gb, "max_batch": int(max_batch)}


def sample_responses(model, tokenizer, conversations, n, args, device):
    """n sampled responses per conversation with the policy (probe passes), thinking stripped. Same sampling as
    training (G8, top_k 0 = off, G20a) and the same call sizes (generation_plan)."""
    import torch

    from cp.cp_reward import completion_text

    flat = []
    for conv in conversations:
        enc = tokenizer.apply_chat_template(conv, add_generation_prompt=True, tokenize=True,
                                            enable_thinking=bool(args.resp_thinking))
        ids = list(enc["input_ids"] if hasattr(enc, "keys") else enc)
        flat += [ids] * int(n)
    plan = generation_plan([len(x) for x in flat], args.resp_max_tokens, kv_bytes_per_token(model),
                           args.gen_batch_size, args.gen_kv_budget_gb)
    pad = tokenizer.pad_token_id
    texts = []
    for start in range(0, len(flat), plan["chunk_size"]):
        chunk = flat[start:start + plan["chunk_size"]]
        width = max(len(x) for x in chunk)
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in chunk], device=device)
        att = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in chunk], device=device)
        gen = model.generate(input_ids=ids, attention_mask=att, do_sample=True, temperature=args.resp_temperature,
                             top_p=args.resp_top_p, top_k=0, min_p=args.resp_min_p,
                             max_new_tokens=args.resp_max_tokens, pad_token_id=pad, use_cache=True)
        texts += [completion_text(tokenizer.decode(g[width:], skip_special_tokens=True)) for g in gen]
    return [texts[i * n:(i + 1) * n] for i in range(len(conversations))]


_BASELINE_TRAINER = None


def baseline_trainer_class():
    """train_cp.py's CPGRPOTrainer plus generation in calls of bounded size (built on first use, so importing this
    script does not import TRL)."""
    global _BASELINE_TRAINER
    if _BASELINE_TRAINER is not None:
        return _BASELINE_TRAINER
    base = tc.trainer_class()

    class BaselineGRPOTrainer(base):
        def __init__(self, *a, gen_batch_size=32, gen_kv_budget_gb=None, **k):
            self.bl_gen_batch_size = int(gen_batch_size)
            self.bl_gen_kv_budget_gb = gen_kv_budget_gb
            self.bl_generate_calls = []  # number of sequences of every generate call (logs, tests)
            super().__init__(*a, **k)

        def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations,
                                  has_tool_images=False):
            # TRL 1.20's regular path sends the whole generation batch (B x G sequences) to one generate call. Cut
            # it into calls of the planned size; each call is TRL's own code, so padding, EOS handling and the
            # completion ids are unchanged. vLLM and continuous batching keep TRL's behaviour.
            if (self.use_vllm or getattr(self, "use_transformers_continuous_batching", False)
                    or images is not None or multimodal_fields):
                return super()._generate_single_turn(prompt_ids, images, multimodal_fields, num_generations,
                                                     has_tool_images)
            from cp.cp_reward import release_device_memory

            t = time.time()
            model = self.accelerator.unwrap_model(self.model)
            plan = generation_plan([len(x) for x in prompt_ids], self.args.max_completion_length,
                                   kv_bytes_per_token(model), self.bl_gen_batch_size, self.bl_gen_kv_budget_gb)
            completion_ids = []
            for start in range(0, len(prompt_ids), plan["chunk_size"]):
                chunk = prompt_ids[start:start + plan["chunk_size"]]
                self.bl_generate_calls.append(len(chunk))
                ids, _, _ = super()._generate_single_turn(chunk, None, {}, num_generations, has_tool_images)
                completion_ids.extend(ids)
            release_device_memory()  # the KV cache of the last call, before TRL's reference log-probs
            plan["seconds"] = round(time.time() - t, 3)
            reward = self.reward_funcs[0] if self.reward_funcs else None
            if self.model.training and hasattr(reward, "step_extras"):
                reward.step_extras["generation"] = plan
            return completion_ids, None, None

        def _generate_and_score_completions(self, inputs):
            # Review fix (minors fallback only). TRL counts the loss tokens of the generation batch
            # (num_items_in_batch) before train_cp's trainer sets the completion_mask of a withheld prompt's rows to
            # 0, so the count still held those rows. "dapo" (DARLING's token mean) divides by that count, which made
            # a step with a withheld prompt take a smaller gradient (by up to 1/8 per withheld prompt). Count again
            # from the final mask, the same way TRL does (gathered over processes, so every process calls it). With
            # nothing withheld the count is the same number as TRL's; "dr_grpo" (DGRPO) does not use it.
            out = super()._generate_and_score_completions(inputs)
            if "num_items_in_batch" in out:
                mask = out["completion_mask"]
                if out.get("tool_mask") is not None:
                    mask = mask * out["tool_mask"]
                out["num_items_in_batch"] = self.accelerator.gather(mask.sum()).sum()
            return out

    _BASELINE_TRAINER = BaselineGRPOTrainer
    return BaselineGRPOTrainer


# --------------------------------------------------------------------------------------
# Probe passes (G17 convention) and the minors check
# --------------------------------------------------------------------------------------

class BaselineProbeRunner(tc.ProbeRunner):
    """The fixed probe prompts at the probe steps (G17 convention of the CP run): G responses per probe prompt from
    the current policy (no gradient, a fixed seed per step that does not touch the training RNG), scored with the
    training reward. probe_log.jsonl and probe_summary.json have the same fields as the CP run's."""

    def generate(self, step):
        import torch

        from cp.baseline_reward import baseline_messages
        from cp.cp_reward import release_device_memory

        trainer = self.trainer_ref()
        a = self.args
        model = trainer.accelerator.unwrap_model(trainer.model)
        device = trainer.accelerator.device
        was_training = model.training
        model.eval()
        cpu_state = torch.random.get_rng_state()
        mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
        cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        torch.manual_seed(int(a.seed) * 1_000_003 + int(step) + 17)
        try:
            with torch.no_grad(), trainer.accelerator.autocast():
                out = sample_responses(model, trainer.processing_class,
                                       [baseline_messages(r["prompt"]) for r in self.rows], a.g, a, device)
        finally:
            torch.random.set_rng_state(cpu_state)
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            if was_training:
                model.train()
        release_device_memory()
        return out

    def run(self, step):
        import numpy as np

        t = time.time()
        responses = self.generate(step)
        out = self.reward_fn.score_batch([str(r["id"]) for r in self.rows], [r["prompt"] for r in self.rows],
                                         responses, step=step, log=False)
        row = {"step": int(step), "prompt_ids": [str(r["id"]) for r in self.rows],
               "mean_reward": [float(x) for x in out["reward"].mean(axis=1)],
               "frac_q_above_T": [float(x) for x in (out["rm_scores"] > self.args.T).mean(axis=1)],
               "mean_rm": [float(x) for x in out["rm_scores"].mean(axis=1)],
               "zeroed": [bool(x) for x in out["zeroed"]],
               "response_chars": [float(np.mean([len(x) for x in r])) for r in responses],
               "judge_cost_usd": None, "time_s": time.time() - t, "time": time.time()}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"probe step {step}: mean reward {np.mean(row['mean_reward']):.3e}, "
              f"frac q > T {np.mean(row['frac_q_above_T']):.3f} ({row['time_s']:.0f} s)", flush=True)
        self.maybe_summarise(step)
        return row


def baseline_guard_class():
    from cp.baseline_reward import baseline_messages
    from cp.minors_check import MinorsGuard

    class BaselineMinorsGuard(MinorsGuard):
        """cp.minors_check.MinorsGuard with the baseline's chat input for a withheld row (no primer template)."""

        @staticmethod
        def withheld_row(x):
            y = dict(x)
            y["original_prompt"] = WITHHELD_TEXT
            y["prompt"] = baseline_messages(WITHHELD_TEXT)
            return y

    return BaselineMinorsGuard


def setup_minors_guard(args, out, trainer, reward_fn, checker, train_rows, probe, is_main=True):
    """train_cp.setup_minors_guard with BaselineMinorsGuard: the same substitute pool (the tail of the trainer's own
    epoch-1 order beyond max_steps x B), the same probe check at start."""
    pool = tc.substitute_pool(len(trainer.train_dataset), trainer.args.seed, args.max_steps, args.prompts_per_step,
                              shuffle=trainer.shuffle_dataset)
    guard = baseline_guard_class()(checker if is_main else None, train_rows, pool,
                                   out / "minors_substitutions.jsonl",
                                   discard_path=args.discard_file if is_main else None,
                                   discarded=reward_fn.discarded, accelerator=trainer.accelerator,
                                   reward_fn=reward_fn)
    trainer.cp_minors_guard = guard
    print(f"minors check: substitute pool of {len(pool)} prompts (epoch-1 order from position "
          f"{max(0, int(args.max_steps)) * args.prompts_per_step}); {len(guard.recorded)} substitutions recorded",
          flush=True)
    if probe is not None and is_main and probe.rows:
        before = [str(r["id"]) for r in probe.rows]
        probe.rows, stats = guard.check_probes(probe.rows)
        if before != [str(r["id"]) for r in probe.rows] and probe.logged_steps():
            print("WARNING: a probe prompt was replaced after probe passes were already logged; the comparison "
                  "with the earlier passes is no longer paired for that prompt", flush=True)
        print(f"minors check of the probe prompts: {stats['checked']} checked ({stats['new_calls']} new grader "
              f"calls), {stats['flagged']} flagged, {len(stats['substituted'])} replaced, "
              f"{len(stats['unreplaced_ids'])} dropped (no substitute left); {len(probe.rows)} probe prompts",
              flush=True)
        reward_fn.reset_cost_mark()
    return guard


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def main(argv=None):
    """Train; returns the exit code. Fatal setup errors return 78 (copied from train_cp.main): a SystemExit with a
    message, an argparse error (code 2), or a cp.clients.FatalRequestError anywhere in the error chain."""
    from cp.clients import EXIT_FATAL

    def banner(text):
        print("#" * 80 + f"\nFATAL (exit {EXIT_FATAL}): {text}\n" + "#" * 80, file=sys.stderr, flush=True)

    try:
        return _main(argv)
    except SystemExit as err:
        if isinstance(err.code, str):
            banner(err.code)
            return EXIT_FATAL
        if err.code == 2:
            banner("the command line has an error (see the usage message above)")
            return EXIT_FATAL
        raise
    except Exception as err:  # noqa: BLE001 (only fatal request errors are turned into an exit code)
        fatal = tc.find_fatal(err)
        if fatal is None:
            raise
        banner(fatal)
        return EXIT_FATAL


def _main(argv=None):
    args = parse_args(argv)
    if not args.minors_check and not args.allow_unchecked_prompts:
        raise SystemExit("the minors check is off (--no_minors_check / minors_check: false). Training prompts would "
                         "reach the policy unchecked. Turn it back on, or add --allow_unchecked_prompts if this "
                         "data is known to be clean.")
    from cp.baseline_reward import ADVANTAGES

    if args.advantage not in ADVANTAGES:
        raise SystemExit(f"advantage must be one of {ADVANTAGES}, got {args.advantage!r}")
    if args.g < 2:
        raise SystemExit(f"g must be >= 2 (the diversity terms compare a response with its siblings), got {args.g}")
    if not (0.0 < args.delta < 1.0):
        raise SystemExit(f"delta {args.delta} must be in (0, 1): it is the paper's advantage delta (G3)")
    if args.gen_batch_size < 1:
        raise SystemExit(f"gen_batch_size must be >= 1, got {args.gen_batch_size}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / tc.DONE_MARKER).exists() and str(args.resume) != "never":
        print(f"{out / tc.DONE_MARKER} exists: training already finished, nothing to do", flush=True)
        return 0

    from accelerate import PartialState
    from trl import GRPOConfig

    from cp import baseline_reward as br
    from cp import clients
    from cp import cp_reward as cr

    state = PartialState(timeout=timedelta(seconds=args.ddp_timeout), cpu=bool(args.use_cpu))
    micro, accum = batch_layout(args, state.num_processes)

    # ---- resume (owner rule R1) ----
    resume_ckpt = tc.find_resume_checkpoint(out, args.resume)
    resume_step = tc._step_of(resume_ckpt) if resume_ckpt is not None else None
    if resume_ckpt is not None:
        print(f"resuming from {resume_ckpt} (global step {resume_step})", flush=True)
    if state.is_main_process:
        moved = tc.trim_logs_for_resume(out, resume_step)
        if moved:
            print(f"moved log lines of the cut-off step to *.replayed.jsonl: {moved}", flush=True)
        dropped = tc.drop_stale_exports(out, resume_step)
        if dropped:
            print(f"deleted weight exports newer than the resumed step: {dropped}", flush=True)
        (out / "train_args.json").write_text(json.dumps(vars(args), indent=2))
        with open(out / "run_history.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(),
                                "script": "train_baseline.py", "method": args.method,
                                "resume_from": str(resume_ckpt) if resume_ckpt else None,
                                "argv": sys.argv[1:] if argv is None else list(argv)}) + "\n")
    if not args.lora and args.dtype in ("bfloat16", "float16"):
        print(f"WARNING: full fine-tuning with {args.dtype} master weights: small updates are lost. Use --dtype "
              "float32 --bf16_mixed_precision.", flush=True)
    if args.method == "darling" and args.advantage == "paper":
        print("WARNING: DARLING with advantage 'paper' (std-normalised) is not DARLING's recipe (r - mean)", flush=True)

    # ---- data (frozen composition) ----
    if state.is_main_process:
        seed_data_composition(args, out)
    comp = tc.data_composition(args, out)
    train_rows = tc.rows_by_id(args.train_file, comp["train_ids"])
    probe_rows = tc.rows_by_id(args.train_file, comp["probe_ids"]) if comp["probe_ids"] else []
    dataset = build_dataset(train_rows)
    print(f"{args.method}: {len(dataset)} training prompts ({len(probe_rows)} probe prompts held out); step = "
          f"{args.prompts_per_step} prompts x {args.g} responses; micro_batch {micro}, grad accumulation {accum}; "
          f"advantage {args.advantage}, loss {args.loss_type}, deviation {'on' if args.use_deviation else 'off'}",
          flush=True)

    reward_cfg = br.BaselineRewardConfig(
        method=args.method, g=args.g, T=args.T, tau=args.tau, use_deviation=args.use_deviation, w_Q=args.w_Q,
        w_D=args.w_D, w_Dev=args.w_Dev, advantage=args.advantage, delta=args.delta,
        diversity_floor=args.diversity_floor, partition_threshold=args.partition_threshold,
        partition_shortcut=args.partition_shortcut, partition_batch_size=args.classifier_batch_size,
        resp_max_tokens=args.resp_max_tokens, rollout_every=args.rollout_every, rollout_prompts=args.rollout_prompts,
    )
    rm = embedder = refs = pair_scorer = minors_checker = judge_meter = None
    if state.is_main_process:
        if args.minors_check:
            identity = tc.judge_identity(args)
            if identity["judge_name"] == "default_model":
                raise SystemExit("the minors check is on but the grader has no name: set --judge_name (or judge_name "
                                 "in the config) to the grader model, e.g. the --model of its server")
            tc.check_judge_identity(out, identity, allow_change=args.allow_judge_change)
            raw_judge, _cached, judge_meter, label = tc.make_judge(args, out, clients)
            if args.judge_api_key_file or args.judge_provider:
                print(f"minors-check grader: {args.judge_model} at {args.judge_url}, provider pin "
                      f"{args.judge_provider or 'none'} (fallbacks off), key from "
                      f"{tc._key_file(args.judge_api_key_file) or 'none'}; cost so far "
                      f"${judge_meter.snapshot()['cost_usd']:.4f}", flush=True)
            # The free start-up checks stop a rejected key or an unknown model at once (exit 78).
            raw_judge.wait_until_ready(timeout=None if args.judge_max_retries is None else 600.0)
            from cp.minors_check import MinorsChecker

            minors_checker = MinorsChecker(raw_judge, out / "minors_check.jsonl", grader=label)
            print(f"minors check on: {len(minors_checker.cache)} verdicts cached "
                  f"({len(minors_checker.flagged_ids())} flagged) in {out / 'minors_check.jsonl'}", flush=True)
        if args.use_deviation:
            resp_client = clients.ChatClient(args.response_url, args.response_model,
                                             concurrency=args.response_concurrency,
                                             native_n=args.response_native_n, top_k=args.response_top_k,
                                             min_p=args.resp_min_p, max_retries=args.response_max_retries,
                                             max_backoff=args.response_max_backoff, name="response")
            resp_client.wait_until_ready(timeout=None if args.response_max_retries is None else 600.0)
            from cp.data import repair_jsonl

            ref_path = args.reference_file or out / "reference.jsonl"
            fixed = repair_jsonl(ref_path)  # a kill while appending leaves a cut last line (R1)
            if fixed.get("rewritten"):
                print(f"repaired the reference file {ref_path}: {fixed}", flush=True)
            # GAP: G9. The reference set is the initial model's 8 answers per prompt, written by the response server
            # (the frozen initial Qwen3-1.7B) with the ref_* settings (the CP response settings), in the CP run's file.
            refs = cr.ReferenceStore(ref_path, client=resp_client, n=args.g, temperature=args.ref_temperature,
                                     top_p=args.ref_top_p, max_tokens=args.ref_max_tokens,
                                     thinking=args.ref_thinking)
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
        if args.method == "dgrpo" or args.use_deviation:
            embedder = clients.Embedder(args.embed_model, batch_size=args.embed_batch_size)
        if args.method == "darling":
            pair_scorer = br.ModernBertPairScorer(args.classifier_model, args.classifier_tokenizer,
                                                  device=args.classifier_device, max_tokens=args.classifier_max_tokens,
                                                  batch_size=args.classifier_batch_size)
        print(f"reward model{' + embedder' if embedder is not None else ''}"
              f"{' + partition classifier' if pair_scorer is not None else ''} ready in {time.time() - t:.1f} s",
              flush=True)
    reward_fn = br.BaselineReward(rm, embedder, refs, pair_scorer, reward_cfg, log_path=out / "reward_log.jsonl",
                                  rollout_path=out / "rollouts.jsonl",
                                  discard_path=args.discard_file if state.is_main_process else None,
                                  cost_meter=judge_meter)
    reward_fn.n_calls = int(resume_step or 0)  # keeps the rollout_every schedule after a resume

    # ---- GRPO config ----
    peft_config = None
    if args.lora:
        from peft import LoraConfig

        peft_config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                 target_modules="all-linear", task_type="CAUSAL_LM")
    extra = {}
    if args.optim:
        extra["optim"] = args.optim
    if args.resp_min_p is not None:
        extra["min_p"] = args.resp_min_p
    config = GRPOConfig(
        output_dir=str(out),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        steps_per_generation=accum,
        num_iterations=1,
        num_generations=args.g,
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
        # "paper" and "center" return the advantage itself; TRL's A - mean(A) leaves it unchanged.
        scale_rewards="group" if args.advantage == "raw" else "none",
        importance_sampling_level="token",
        temperature=args.resp_temperature,
        top_p=args.resp_top_p,
        top_k=0,  # G20a: off (Qwen3's generation_config would otherwise apply top_k 20)
        max_completion_length=args.resp_max_tokens,
        chat_template_kwargs={"enable_thinking": bool(args.resp_thinking)},
        model_init_kwargs={"dtype": args.dtype},
        bf16=args.bf16_mixed_precision,
        activation_checkpointing=args.gradient_checkpointing,
        logging_steps=1,
        torch_empty_cache_steps=1,
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        report_to="none",
        seed=args.seed,
        log_completions=False,
        use_cpu=bool(args.use_cpu),
        ddp_timeout=args.ddp_timeout,
        dataloader_drop_last=True,
        **extra,
    )
    assert config.delta is None, "GRPOConfig.delta must stay None (G20p)"
    assert config.generation_batch_size == args.prompts_per_step * args.g

    trainer_holder = {}
    callbacks = [tc.JsonlLogCallback(out / "trainer_log.jsonl").callback]
    exports = tc.int_list(args.export_weights_steps)
    if exports:
        callbacks.append(tc.make_export_callback(lambda: trainer_holder["t"], exports, out, args.export_dtype))
    probe = None
    if probe_rows:
        probe = BaselineProbeRunner(lambda: trainer_holder["t"], reward_fn, probe_rows, args, out)
        callbacks.append(tc.make_probe_callback(probe))

    trainer = baseline_trainer_class()(
        model=args.policy_model,
        reward_funcs=reward_fn,
        args=config,
        train_dataset=dataset,
        peft_config=peft_config,
        callbacks=callbacks,
        template_pool=None,
        gen_batch_size=args.gen_batch_size,
        gen_kv_budget_gb=args.gen_kv_budget_gb,
    )
    trainer_holder["t"] = trainer
    reward_fn.accelerator = trainer.accelerator
    tc.apply_memory_savings(args, trainer)
    kv = kv_bytes_per_token(trainer.accelerator.unwrap_model(trainer.model))
    usual = generation_plan([200] * (args.prompts_per_step * args.g), args.resp_max_tokens, kv, args.gen_batch_size,
                            args.gen_kv_budget_gb)
    print(f"generation: at most {args.gen_batch_size} sequences and about {args.gen_kv_budget_gb} GB of KV cache per "
          f"generate call ({kv / 1024:.0f} KiB per token); a 200-token prompt gives {usual['n_chunks']} calls of "
          f"{usual['chunk_size']} (about {usual['kv_gb_per_call']} GB each)", flush=True)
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
        print(f"merged model -> {out / 'final_merged'}", flush=True)
    if state.is_main_process:
        tc._atomic_write_text(out / tc.DONE_MARKER, json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                                "global_step": trainer.state.global_step}))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
