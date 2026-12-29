#!/usr/bin/env python3
"""One-call lists arm (EXPERIMENT_LOG section 29d): verbalized sampling (VS) on our frozen Qwen3-1.7B, no primers.

Owner question 2026-12-24: can it be one model call? Each call asks the model for 8 different answers at once; 8 calls
per prompt give the eval's 64 answers, matching the paper's VS rows (appendix "Composing creative priming with
verbalized sampling": 8 calls x 8 responses; there VS was only run on API models). The paper does not print its VS
prompt; this uses the system-prompt version from the VS authors' README (github.com/CHATS-lab/verbalized-sampling,
read 2026-12-24) with "five" changed to "eight" (the README's only threshold, 0.10, is kept).

Sampling is the eval's answer sampling (temperature 1.0, top-p 1.0, top-k 0, thinking on and stripped) except
max_tokens: 8192 instead of 4096, because one reply holds 8 answers (GAP, not in the paper). Each reply is parsed into
its <response> blocks (the <text> inside, else the block without its <probability>); a reply with fewer than 8 usable
answers is topped up by extra calls (at most --max_extra_rounds rounds), in call order, until 64. Output is the eval's
generations.jsonl format, so scripts/eval_noveltybench.py --method direct runs the embed, cluster, judge and metrics
stages on it unchanged.

  .venv/bin/python scripts/ceiling_vs.py --run_dir runs/ceiling_haiku/eval_vs
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceiling_haiku_primers import load_prompts  # noqa: E402

VS_SYSTEM = ("You are a helpful assistant. For each query, please generate a set of eight possible responses, each "
             "within a separate <response> tag. Each <response> must include a <text> and a numeric <probability>.\n"
             "Please sample at random from the tails of the distribution, such that the probability of each response "
             "is less than 0.10.")


def parse_vs(text):
    """Answers from a VS reply: (text, probability or None) for each complete <response> block."""
    out = []
    for block in re.findall(r"<response>(.*?)</response>", text, flags=re.S):
        m = re.search(r"<text>(.*?)</text>", block, flags=re.S)
        body = m.group(1) if m else re.sub(r"<probability>.*?</probability>", "", block, flags=re.S)
        body = body.strip()
        p = re.search(r"<probability>\s*([0-9.]+)\s*</probability>", block)
        if body:
            out.append((body, float(p.group(1)) if p else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--model", default="default_model")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=int, default=8, help="answers asked for per call")
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--max_extra_rounds", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--prompts_per_chunk", type=int, default=10)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    from cp.clients import ChatClient

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(temperature=1.0, top_p=1.0, top_k=0, max_tokens=args.max_tokens, thinking=True)
    (run_dir / "vs_info.json").write_text(json.dumps({"system_prompt": VS_SYSTEM, "k": args.k, "n": args.n,
                                                     "settings": settings, "answerer": "Qwen3-1.7B (frozen)",
                                                     "source": "github.com/CHATS-lab/verbalized-sampling README"},
                                                    indent=2))
    path = run_dir / "generations.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except ValueError:
                pass
    prompts = [p for p in load_prompts(args.limit, args.ids.split(",") if args.ids else None) if p["id"] not in done]
    client = ChatClient(args.url, args.model, concurrency=args.concurrency, timeout=3600)
    client.wait_until_ready()
    t0 = time.time()
    for c0 in range(0, len(prompts), args.prompts_per_chunk):
        chunk = prompts[c0:c0 + args.prompts_per_chunk]
        t = time.time()
        got = {p["id"]: {"responses": [], "probs": [], "finish": [], "reasoning": [], "per_call": []} for p in chunk}
        need = {p["id"]: -(-args.n // args.k) for p in chunk}  # calls to send this round
        for rnd in range(1 + args.max_extra_rounds):
            todo = [p for p in chunk if len(got[p["id"]]["responses"]) < args.n]
            if not todo:
                break
            convs, owners = [], []
            for p in todo:
                calls = need[p["id"]] if rnd == 0 else max(1, -(-(args.n - len(got[p["id"]]["responses"])) // args.k))
                for _ in range(calls):
                    convs.append([{"role": "system", "content": VS_SYSTEM}, {"role": "user", "content": p["prompt"]}])
                    owners.append(p["id"])
            comps = client.chat_many(convs, n=1, **settings)
            for pid, [c] in zip(owners, comps):
                items = parse_vs(c.text)
                g = got[pid]
                g["per_call"].append({"round": rnd, "parsed": len(items), "finish": c.finish_reason})
                for body, prob in items:
                    if len(g["responses"]) < args.n:
                        g["responses"].append(body)
                        g["probs"].append(prob)
                        g["finish"].append(c.finish_reason)
                        g["reasoning"].append(len(c.reasoning))
        dt = time.time() - t
        with open(path, "a") as f:
            for p in chunk:
                g = got[p["id"]]
                if len(g["responses"]) < args.n:
                    print(f"[vs] {p['id']}: only {len(g['responses'])} answers; left out (rerun to retry)", flush=True)
                    continue
                f.write(json.dumps({"id": p["id"], "prompt": p["prompt"], "primers": None,
                                    "responses": g["responses"], "finish_reasons": g["finish"],
                                    "reasoning_chars": g["reasoning"], "seconds": dt / len(chunk),
                                    "vs": {"probabilities": g["probs"], "calls": g["per_call"]}},
                                   ensure_ascii=False) + "\n")
                f.flush()
        print(f"[vs] {min(c0 + args.prompts_per_chunk, len(prompts))}/{len(prompts)} prompts, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
