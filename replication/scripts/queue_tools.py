"""Small helpers for the job queue (scripts/run_queue.sh, queue/jobs.txt). Run from the project folder.

  export-dir --config C --step N
        print the weight export of step N of the run that config C trains (<output_dir>/export_step_N, or
        <output_dir>/final when N is the last step and the run is done)
  merge (ADAPTER_DIR | --config C --step N) OUT_DIR [--dtype float32]
        merge a LoRA export into its base model with scripts/merge_lora.py, once: a marker file in OUT_DIR
        (queue_merge_done.json, holding the adapter's sha256) makes a re-run skip it
  check-eval RUN_DIR [--expect N]
        the eval run has a summary.json over every NoveltyBench prompt (100); prints counts only
  check-train-config CONFIG
        the training config keeps the owner decisions (LoRA r 64 / alpha 128 / lr 1e-5, B = 8 prompts per step,
        save every step and keep one, minors check on)
  trainer CONFIG
        print the training script for a config: scripts/train_cp.py for cp_* configs, else the baseline trainer
  needs-response-server CONFIG
        exit 0 if the training run of CONFIG talks to the base response server (port 8090), 1 if it does not
  seed-composition --from RUN_DIR_OR_FILE --config C
        before the FIRST start of the run that config C trains, copy another run's frozen prompt list
        (data_composition.json) into its output_dir, so both runs train on the same prompts in the same order and
        hold out the same probe prompts; later calls check that the frozen list is still that copy

Exit codes: 0 ok; 78 a fatal setup problem (the queue stops and the message says what to fix); 1 something a retry
may fix (the queue retries the job).
"""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXIT_FATAL = 78
EXPORT_MARKER = "cp_export_complete.json"  # written last into every weight export by the trainers
DONE_MARKER = "TRAINING_DONE"
MERGE_MARKER = "queue_merge_done.json"
MIN_FREE_GB = 15.0  # a float32 Qwen3-1.7B merge is about 6.9 GB; keep room for the eval caches as well
SAFETENSORS_DTYPE = {"float32": "F32", "bfloat16": "BF16", "float16": "F16"}

# Owner decisions (2026-12-22) that every training run of the queue must keep.
OWNER_TRAIN_SETTINGS = {"lora": True, "lora_r": 64, "lora_alpha": 128, "learning_rate": 1e-5, "prompts_per_step": 8,
                        "save_steps": 1, "save_total_limit": 1, "dtype": "bfloat16"}
REQUIRED_TRAIN_KEYS = ("lora", "output_dir")
# GPU runs only (lambda/plan/h100x4.json; `check-train-config --recipe full_ft`): the paper's full fine-tune of
# configs/cp_small_final.yaml (fp32 master weights, bf16 autocast, lr 1e-6), with the same batch and save rules.
OWNER_FULL_FT_SETTINGS = {"lora": False, "learning_rate": 1e-6, "prompts_per_step": 8, "save_steps": 1,
                          "save_total_limit": 1, "dtype": "float32", "bf16_mixed_precision": True}
RECIPES = {"lora": OWNER_TRAIN_SETTINGS, "full_ft": OWNER_FULL_FT_SETTINGS}
# Where the DGRPO / DARLING trainer may live (scripts/train_cp.py may not be changed while the live run uses it). The
# first one that exists wins: scripts/train_<method>.py (method = first word of the config name), then these.
BASELINE_TRAINERS = ("scripts/train_baseline.py", "scripts/train_baselines.py", "scripts/train_response_baseline.py")


class Fatal(Exception):
    """A setup problem a retry cannot fix (exit 78)."""


class Retry(Exception):
    """Something a retry may fix (exit 1)."""


def _abs(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_config(path):
    import yaml

    p = _abs(path)
    if not p.exists():
        raise Fatal(f"config {path} does not exist")
    cfg = yaml.safe_load(p.read_text()) or {}
    if not isinstance(cfg, dict):
        raise Fatal(f"config {path} is not a mapping of settings")
    return cfg


def output_dir_of(config_path):
    cfg = load_config(config_path)
    if not cfg.get("output_dir"):
        raise Fatal(f"config {config_path} has no output_dir, so its exports cannot be found")
    return _abs(cfg["output_dir"]), cfg


def resolve_export(config_path, step):
    """The weight export of `step` of the run that `config_path` trains."""
    out, cfg = output_dir_of(config_path)
    exp = out / f"export_step_{int(step)}"
    if (exp / EXPORT_MARKER).exists():
        return exp
    done = out / DONE_MARKER
    if done.exists():
        try:
            info = json.loads(done.read_text())
        except ValueError:
            info = {}
        # The end-of-training save (final/) holds the weights after the last step: use it when no export was asked
        # for at that step.
        if int(info.get("global_step", -1)) == int(step) and (out / "final" / "adapter_config.json").exists():
            return out / "final"
    raise Fatal(f"no complete weight export of step {step} in {_rel(out)} (expected {_rel(exp)}/{EXPORT_MARKER}; "
                f"export_weights_steps in {config_path}: {cfg.get('export_weights_steps')}). Has that training job "
                "finished, and does its config export this step?")


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def safetensors_dtypes(path):
    """The set of tensor dtypes in a .safetensors file, read from its JSON header (no weights are loaded)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {v["dtype"] for k, v in header.items() if k != "__metadata__"}


def merge(adapter_dir, out_dir, dtype="float32", min_free_gb=MIN_FREE_GB, python=None, merge_script=None):
    """Merge a LoRA export into its base model (scripts/merge_lora.py), once. Returns "merged" or "already merged".

    GAP: not in the paper (it fully fine-tunes, so there is nothing to merge). The default is float32, not bf16:
    measured on this run's step-2 adapter (2026-12-23), rounding W + dW to bf16 removes 94% of the update (the update
    is about 1e-4 of the weights, below bf16's step size), and extrapolated to step 200 it still leaves 20% to 81%
    rounding error. A float32 merge keeps W_bf16 + dW exactly, which is the function the run trained (bf16 base plus
    the fp32 adapter). It costs disk (about 6.9 GB per merge) and serving memory and speed (see run_model_server.sh).
    """
    adapter_dir, out_dir = _abs(adapter_dir), _abs(out_dir)
    cfg_path = adapter_dir / "adapter_config.json"
    weights = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.exists() or not weights.exists():
        raise Fatal(f"{_rel(adapter_dir)} is not a LoRA adapter export (no adapter_config.json / "
                    "adapter_model.safetensors); the owner decision is LoRA for every training run")
    if not (adapter_dir / EXPORT_MARKER).exists() and not (adapter_dir.name == "final"
                                                           and (adapter_dir.parent / DONE_MARKER).exists()):
        raise Fatal(f"{_rel(adapter_dir)} has no {EXPORT_MARKER}: the export is incomplete (cut off by a crash?)")
    if dtype not in SAFETENSORS_DTYPE:
        raise Fatal(f"dtype {dtype} is not one of {sorted(SAFETENSORS_DTYPE)}")
    base = json.loads(cfg_path.read_text()).get("base_model_name_or_path")
    ident = {"adapter_dir": _rel(adapter_dir), "adapter_sha256": sha256_file(weights), "dtype": dtype,
             "base_model": base}
    marker = out_dir / MERGE_MARKER
    if marker.exists():
        try:
            old = json.loads(marker.read_text())
        except ValueError:
            old = {}
        same = all(old.get(k) == ident[k] for k in ("adapter_sha256", "dtype", "base_model"))
        if same and (out_dir / "config.json").exists():
            print(f"[merge] {_rel(out_dir)} is already merged from {ident['adapter_dir']} ({dtype}); skipped")
            return "already merged"
        print(f"[merge] {_rel(out_dir)} holds another merge ({old.get('adapter_dir')}); writing over it", flush=True)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir.parent).free / 1e9
    if free_gb < min_free_gb:
        raise Fatal(f"only {free_gb:.1f} GB of disk is free (a merge needs {min_free_gb:.0f} GB). The queue never "
                    "deletes anything: free space (for example runs/merged/* folders whose evals are done), then "
                    "start the queue again")
    python = python or sys.executable
    merge_script = merge_script or str(ROOT / "scripts" / "merge_lora.py")
    t0 = time.time()
    print(f"[merge] {ident['adapter_dir']} (base {base}) -> {_rel(out_dir)} in {dtype} ...", flush=True)
    # A half-written OUT_DIR from an earlier crash is simply written over by save_pretrained (same file names).
    proc = subprocess.run([python, merge_script, str(adapter_dir), str(out_dir), "--dtype", dtype], cwd=str(ROOT))
    if proc.returncode != 0:
        raise Retry(f"scripts/merge_lora.py exited with code {proc.returncode}")
    shards = sorted(out_dir.glob("*.safetensors"))
    if not (out_dir / "config.json").exists() or not shards:
        raise Retry(f"the merge wrote no config.json / *.safetensors into {_rel(out_dir)}")
    found = set().union(*(safetensors_dtypes(s) for s in shards))
    if found != {SAFETENSORS_DTYPE[dtype]}:
        raise Fatal(f"the merged weights in {_rel(out_dir)} are {sorted(found)}, not {SAFETENSORS_DTYPE[dtype]}")
    from cp.data import atomic_write_text

    atomic_write_text(marker, json.dumps({**ident, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "seconds": round(time.time() - t0, 1)}, indent=1))
    print(f"[merge] done in {time.time() - t0:.0f} s", flush=True)
    return "merged"


def n_eval_prompts():
    from cp.data import EVAL_JSONL, load_eval_prompts

    return len(load_eval_prompts(EVAL_JSONL))


def check_eval(run_dir, expect=None):
    """0 if run_dir/summary.json covers every eval prompt, else 1 (a re-run of the eval resumes the missing ones)."""
    path = _abs(run_dir) / "summary.json"
    if not path.exists():
        print(f"[check-eval] {run_dir}: no summary.json yet")
        return 1
    try:
        summary = json.loads(path.read_text())
    except ValueError:
        print(f"[check-eval] {run_dir}: summary.json does not parse")
        return 1
    expect = n_eval_prompts() if expect is None else int(expect)
    n = int(summary.get("n_prompts") or 0)
    jf = summary.get("judge_failures") or {}
    cost = (summary.get("judge_cost") or {}).get("usd_total")
    print(f"[check-eval] {run_dir}: {n}/{expect} prompts; judge failures {jf.get('responses_failed')}/"
          f"{jf.get('responses_total')} (reference {jf.get('reference_responses_failed')}); eval-judge cost "
          f"${cost if cost is not None else 'n/a'}")
    return 0 if n == expect else 1


def _same(a, b):
    if isinstance(b, bool) or isinstance(a, bool):
        return a is b or a == b
    if isinstance(b, (int, float)):
        try:  # PyYAML reads "1e-5" (no dot) as a string; compare it as a number
            return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(b)))
        except (TypeError, ValueError):
            return False
    return str(a) == str(b)


def check_train_config(config_path, recipe="lora"):
    """Fatal if the config contradicts an owner decision; warnings for settings it leaves to the trainer's default.
    recipe: "lora" (the Mac queue's owner decisions, the default) or "full_ft" (GPU runs only)."""
    cfg = load_config(config_path)
    problems, warnings = [], []
    if recipe not in RECIPES:
        raise Fatal(f"unknown recipe {recipe!r} (one of {', '.join(RECIPES)})")
    for key in REQUIRED_TRAIN_KEYS:
        if key not in cfg:
            problems.append(f"{key} is not set")
    for key, want in RECIPES[recipe].items():
        if key not in cfg:
            warnings.append(f"{key} is not set (owner decision: {want}); the trainer's default is used")
        elif not _same(cfg[key], want):
            problems.append(f"{key} = {cfg[key]!r}, but the owner decision is {want!r}")
    if cfg.get("minors_check") is False or cfg.get("no_minors_check"):
        problems.append("the minors check is off (owner rule: mandatory for every training run on real data)")
    elif "minors_check" not in cfg:
        warnings.append("minors_check is not set (on by default in scripts/train_cp.py; the baseline trainer must "
                        "default to on as well)")
    if cfg.get("resume") not in (None, "auto"):
        warnings.append(f"resume = {cfg.get('resume')!r} (pause-safe restarts need resume: auto)")
    if cfg.get("lora") and cfg.get("merge_at_end"):
        # Review fix: a warning, not fatal (it changes nothing in training), but the artifact it writes is a trap.
        warnings.append("merge_at_end is on: the trainer's end-of-run merge is bf16, which rounds most of the LoRA "
                        "update away, so never serve <output_dir>/final_merged (the queue merges exports in float32)")
    for w in warnings:
        print(f"[check-train-config] {config_path}: WARNING: {w}")
    if problems:
        raise Fatal(f"{config_path} breaks owner decisions: " + "; ".join(problems))
    print(f"[check-train-config] {config_path}: ok")


def trainer(config_path):
    """The training script for a config (printed on stdout for TRAIN_SCRIPT=...)."""
    load_config(config_path)
    stem = Path(config_path).stem.lower()
    if stem.startswith("gpu_"):  # GPU runs (configs/gpu_<method>_<variant>.yaml): the same rule after the prefix
        stem = stem[len("gpu_"):]
    if stem.startswith("cp_"):
        return ROOT / "scripts" / "train_cp.py"
    method = stem.split("_")[0]
    candidates = [f"scripts/train_{method}.py", *BASELINE_TRAINERS]
    for c in candidates:
        if (ROOT / c).exists():
            print(f"[trainer] {config_path}: {c}", file=sys.stderr)
            return ROOT / c
    raise Fatal(f"no training script for {config_path}: none of {candidates} exists. Add the baseline trainer at one "
                "of these paths, or put TRAIN_SCRIPT=<script> in that job's line in queue/jobs.txt")


def needs_response_server(config_path):
    """True if the training run talks to the base response server.

    CP always does (the response model answers every primer). DGRPO and DARLING sample from the policy itself; they
    use the server only with use_deviation, to write reference answers missing from reference_file. But then
    scripts/train_baseline.py waits for the server at start-up for as long as it takes (wait_until_ready with
    timeout None, since response_max_retries is null), so with the server stopped the job would wait forever.
    GAP: not in the paper (a scheduling detail). The task said to stop the server before every DGRPO / DARLING
    training; we stop it only when the run does not use it. Memory with it running is the live CP run's layout (a
    1.7B LoRA policy with micro_batch 4 plus an idle bf16 Qwen3-1.7B server), which runs within the 40 GB limit.
    """
    cfg = load_config(config_path)
    if Path(config_path).stem.lower().startswith("cp_") or cfg.get("method") in (None, "cp"):
        return True
    return bool(cfg.get("use_deviation", False))


def seed_composition(source, config_path):
    """Give the run of config_path the frozen prompt list of another run. Returns "copied" or "kept".

    Why (review fix): a run freezes its prompt list in <output_dir>/data_composition.json at its first start, built
    from train_file minus the discard list AT THAT MOMENT. The discard list grows while the live CP run trains (the
    minors check and grader refusals add ids), so a later run building its own list gets fewer prompts, and
    torch.randperm over a different n gives a completely different epoch order, substitute pool and probe set. Then
    "CP without deviation" would not be compared on the same prompts as "CP with deviation". scripts/train_cp.py has
    no data_composition_from setting (and may not be changed while the live run uses it), but it keeps an existing
    data_composition.json unchanged, so copying the file in before the first start is enough. Prompts discarded
    later are still swapped out at batch time by the minors guard (owner rule R4), the same way in both runs.

    GAP: not in the paper (the paper does not say whether its ablation rows share prompts; pairing them is our
    choice, as for the DGRPO / DARLING configs' data_composition_from). The copy is made by
    scripts/train_baseline.py's seed_data_composition (same checks, same atomic write, same "copied_from" note).
    Only data_composition.json is copied: the minors verdicts and substitutions are made by the run itself, so every
    prompt on the discard list is swapped out at every step, as the owner rule asks.

    source       a run folder (its data_composition.json is used) or a data_composition.json file
    config_path  the config of the run to seed (its output_dir and train_file)
    Fatal when the source is missing or malformed, when it was built from another train_file, or when the run
    already has a frozen list that is not the source's (the comparison would not be paired; nothing is changed).
    """
    from types import SimpleNamespace

    out, cfg = output_dir_of(config_path)
    src = _abs(source)
    if src.is_dir():
        src = src / "data_composition.json"
    dest = out / "data_composition.json"

    def read(path, what):
        try:
            comp = json.loads(Path(path).read_text())
        except (OSError, ValueError) as err:
            raise Fatal(f"{what} {_rel(path)}: cannot read it ({err})")
        if not isinstance(comp, dict) or not isinstance(comp.get("train_ids"), list) \
                or not isinstance(comp.get("probe_ids"), list):
            raise Fatal(f"{what} {_rel(path)}: not a data_composition.json (no train_ids / probe_ids)")
        return comp

    comp = read(src, "seed-composition source")
    train_file = cfg.get("train_file")
    if train_file and comp.get("train_file") and _abs(comp["train_file"]).resolve() != _abs(train_file).resolve():
        raise Fatal(f"{_rel(src)} was built from {comp['train_file']}, but {config_path} trains on {train_file}; "
                    "the prompt ids would not match")
    if dest.exists():
        have = read(dest, "frozen prompt list")
        if have["train_ids"] != comp["train_ids"] or have["probe_ids"] != comp["probe_ids"]:
            raise Fatal(f"{_rel(dest)} already exists and is not the prompt list of {_rel(src)} "
                        f"({len(have['train_ids'])} vs {len(comp['train_ids'])} training prompts, "
                        f"{len(have['probe_ids'])} vs {len(comp['probe_ids'])} probe prompts), so the two runs would "
                        "not train on the same prompts. Nothing was changed. If that run has not trained yet, move "
                        "its output folder away and start the queue again; otherwise decide whether an unpaired "
                        "comparison is acceptable and take this step out of the job")
        print(f"[seed-composition] {_rel(dest)}: kept (the same {len(have['train_ids'])} training and "
              f"{len(have['probe_ids'])} probe prompts as {_rel(src)})")
        return "kept"
    import scripts.train_baseline as tb

    try:
        tb.seed_data_composition(SimpleNamespace(data_composition_from=str(src)), out)
    except SystemExit as err:  # seed_data_composition stops with a message (exit 78 in the trainer too)
        raise Fatal(str(err.code))
    print(f"[seed-composition] {_rel(src)} -> {_rel(dest)}: {len(comp['train_ids'])} training prompts, "
          f"{len(comp['probe_ids'])} probe prompts")
    return "copied"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export-dir")
    p.add_argument("--config", required=True)
    p.add_argument("--step", type=int, required=True)
    p = sub.add_parser("merge")
    p.add_argument("paths", nargs="+", help="ADAPTER_DIR OUT_DIR, or OUT_DIR with --config and --step")
    p.add_argument("--config")
    p.add_argument("--step", type=int)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--min_free_gb", type=float, default=MIN_FREE_GB)
    p = sub.add_parser("check-eval")
    p.add_argument("run_dir")
    p.add_argument("--expect", type=int, default=None)
    p = sub.add_parser("check-train-config")
    p.add_argument("config")
    p.add_argument("--recipe", choices=sorted(RECIPES), default="lora",
                   help="lora: the Mac queue's owner decisions (default); full_ft: GPU full fine-tune runs")
    p = sub.add_parser("trainer")
    p.add_argument("config")
    p = sub.add_parser("needs-response-server")
    p.add_argument("config")
    p = sub.add_parser("seed-composition")
    p.add_argument("--from", dest="source", required=True, help="a run folder or its data_composition.json")
    p.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "export-dir":
            print(_rel(resolve_export(args.config, args.step)))
        elif args.cmd == "merge":
            if args.config is not None or args.step is not None:
                if args.config is None or args.step is None or len(args.paths) != 1:
                    raise Fatal("merge with --config needs --step and exactly one path (OUT_DIR)")
                adapter, out = resolve_export(args.config, args.step), args.paths[0]
            elif len(args.paths) == 2:
                adapter, out = args.paths
            else:
                raise Fatal("merge needs ADAPTER_DIR OUT_DIR (or --config C --step N OUT_DIR)")
            merge(adapter, out, dtype=args.dtype, min_free_gb=args.min_free_gb)
        elif args.cmd == "check-eval":
            return check_eval(args.run_dir, args.expect)
        elif args.cmd == "check-train-config":
            check_train_config(args.config, args.recipe)
        elif args.cmd == "trainer":
            print(trainer(args.config))
        elif args.cmd == "needs-response-server":
            need = needs_response_server(args.config)
            print(f"[needs-response-server] {args.config}: {'yes' if need else 'no'}", file=sys.stderr)
            return 0 if need else 1
        elif args.cmd == "seed-composition":
            seed_composition(args.source, args.config)
        return 0
    except Fatal as err:
        bar = "#" * 80
        print(f"{bar}\nFATAL (exit {EXIT_FATAL}): {err}\n{bar}", file=sys.stderr, flush=True)
        return EXIT_FATAL
    except Retry as err:
        print(f"ERROR (a retry may fix it): {err}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
