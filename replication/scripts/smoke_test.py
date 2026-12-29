"""End-to-end smoke test at tiny scale on this Mac.

    .venv/bin/python scripts/smoke_test.py [--judge mlx-community/Meta-Llama-3.1-8B-Instruct-4bit]

1. starts two mlx_lm servers: the frozen response model (Qwen3-0.6B bf16, port 8090) and the judge
   (port 8091; used as the primer judge AND as a stand-in for the eval quality judge);
2. trains 2 GRPO steps (2 prompts per step, G_CP 2, G_resp 2, LoRA on Qwen/Qwen3-0.6B) with the real
   Skywork reward model and Qwen3-Embedding-0.6B;
3. evaluates direct generation, the untrained primer and the trained primer (LoRA adapter) on 2
   NoveltyBench prompts with n = 4 (jina v5 embeddings, deberta clusters, all Table 1 metrics);
4. stops the servers (also on errors) and writes runs/smoke/timings.json.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cp.servers import MLXServer  # noqa: E402

PY = sys.executable


def run(cmd, log):
    print("$", " ".join(cmd), flush=True)
    t = time.time()
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    dt = time.time() - t
    if proc.returncode != 0:
        print(open(log).read()[-4000:])
        raise SystemExit(f"command failed ({proc.returncode}); log: {log}")
    print(f"  ok in {dt:.1f} s (log {log})", flush=True)
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--response", default="mlx-community/Qwen3-0.6B-bf16")
    ap.add_argument("--judge", default="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--out", default=str(ROOT / "runs/smoke"))
    ap.add_argument("--fresh", action="store_true", help="delete --out first")
    args = ap.parse_args()

    out = Path(args.out)
    if args.fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    timings = {}

    resp = MLXServer(args.response, port=8090, log=logs / "server_response.log")
    judge = MLXServer(args.judge, port=8091, log=logs / "server_judge.log")
    try:
        t = time.time()
        resp_url = resp.start()
        judge_url = judge.start()
        timings["servers_start_s"] = time.time() - t

        train_dir = out / "train"
        timings["train_total_s"] = run([
            PY, "scripts/train_cp.py",
            "--policy_model", args.policy,
            "--response_url", resp_url, "--judge_url", judge_url, "--judge_name", str(args.judge),
            "--limit_prompts", "4", "--prompts_per_step", "2", "--g_cp", "2", "--g_resp", "2",
            "--micro_batch", "2", "--max_steps", "2", "--save_steps", "1000",
            "--rollout_every", "1", "--rollout_prompts", "2",
            "--output_dir", str(train_dir), "--lora",
        ], logs / "train.log")

        common = ["--limit", "2", "--n", "4", "--prompts_per_chunk", "2",
                  "--response_url", resp_url, "--judge_url", judge_url]
        ev = out / "eval"
        timings["eval_direct_s"] = run([PY, "scripts/eval_noveltybench.py", "--method", "direct",
                                        "--run_dir", str(ev / "direct"), "--name", "direct", *common],
                                       logs / "eval_direct.log")
        timings["eval_untrained_primer_s"] = run([
            PY, "scripts/eval_noveltybench.py", "--method", "primer", "--run_dir", str(ev / "cp_untrained"),
            "--name", "CP (untrained)", "--reference_run", str(ev / "direct"),
            "--primer_backend", "openai", "--primer_url", resp_url, *common,
        ], logs / "eval_cp_untrained.log")
        timings["eval_trained_primer_s"] = run([
            PY, "scripts/eval_noveltybench.py", "--method", "primer", "--run_dir", str(ev / "cp_trained"),
            "--name", "CP (2 steps)", "--reference_run", str(ev / "direct"),
            "--primer_backend", "hf", "--primer_path", str(train_dir / "final"), *common,
        ], logs / "eval_cp_trained.log")
    finally:
        judge.stop()
        resp.stop()

    # Per-step training timings from the reward log and the trainer log.
    steps = [json.loads(l) for l in open(out / "train" / "reward_log.jsonl")]
    timings["reward_calls"] = [s["timings"] for s in steps]
    tlog = [json.loads(l) for l in open(out / "train" / "trainer_log.jsonl")]
    timings["trainer_step_time_s"] = [r["step_time"] for r in tlog if "step_time" in r]
    for name in ("direct", "cp_untrained", "cp_trained"):
        tl = [json.loads(l) for l in open(out / "eval" / name / "timings.jsonl")]
        timings[f"eval_{name}_stages_s"] = tl[-1]
    (out / "timings.json").write_text(json.dumps(timings, indent=2))
    print(json.dumps(timings, indent=2))
    for name in ("direct", "cp_untrained", "cp_trained"):
        print(open(out / "eval" / name / "table1.md").read())


if __name__ == "__main__":
    main()
