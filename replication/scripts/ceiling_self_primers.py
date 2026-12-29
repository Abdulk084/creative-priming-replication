#!/usr/bin/env python3
"""Self-set arm (EXPERIMENT_LOG section 29d): our untrained Qwen3-1.7B writes its OWN set of 64 primers with the same
set prompt Haiku got in the set64 arm (scripts/ceiling_haiku_primers.py SET_TEMPLATE: calls of 16, each told to avoid
the pieces already written). It then answers them itself (scripts/ceiling_eval.py). Owner question 2026-12-24: can one
model do both roles, with no training and no stronger model? If this arm comes close to set64, the gain is from
coordinating the set, not from Haiku.

Primer-writer sampling is the eval's primer sampling (temperature 1.0, top-p 1.0, top-k 0 sent, thinking off), with
max_tokens raised from 512 to 3072 because one call writes 16 pieces. All prompts run in rounds: each round sends one
call per unfinished prompt (requests in parallel), parses the JSON array, keeps new unique pieces. A reply with no JSON
array falls back to list lines (a small model sometimes writes a numbered list); every call is logged in calls.jsonl.

  .venv/bin/python scripts/ceiling_self_primers.py --out_dir runs/ceiling_haiku/selfset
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
from ceiling_haiku_primers import AVOID, SET_TEMPLATE, load_prompts, parse_list  # noqa: E402
from cp.templates import user_messages  # noqa: E402


def parse_lines(text):
    """Fallback when there is no JSON array: list lines ("1. ...", "- ...", "* ...") of at least 15 words."""
    out = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:\d+[.)]|[-*\u2022])\s+(.*\S)\s*$", line)
        if m and len(m.group(1).split()) >= 15:
            out.append(m.group(1).strip().strip('"'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--model", default="default_model")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--max_rounds", type=int, default=30)
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    from cp.clients import ChatClient

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "set_template.txt").write_text(SET_TEMPLATE)
    settings = dict(temperature=1.0, top_p=1.0, top_k=0, max_tokens=args.max_tokens, thinking=False)
    (out / "info.json").write_text(json.dumps({"writer": "Qwen3-1.7B (untrained, the frozen answer model)",
                                               "server": args.url, "settings": settings, "n": args.n,
                                               "chunk": args.chunk, "max_rounds": args.max_rounds}, indent=2))
    prompts = load_prompts(args.limit, args.ids.split(",") if args.ids else None)
    path = out / "primers.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}
    todo = [p for p in prompts if p["id"] not in done]
    have = {p["id"]: [] for p in todo}
    calls = {p["id"]: 0 for p in todo}
    client = ChatClient(args.url, args.model, concurrency=args.concurrency, timeout=1800)
    client.wait_until_ready()
    t0 = time.time()
    for rnd in range(1, args.max_rounds + 1):
        if not todo:
            break
        convs = []
        for p in todo:
            k = min(args.chunk, args.n - len(have[p["id"]]))
            avoid = AVOID.format(existing=json.dumps(have[p["id"]], ensure_ascii=False)) if have[p["id"]] else ""
            convs.append(user_messages(SET_TEMPLATE.format(k=k, avoid=avoid, original_prompt=p["prompt"])))
        comps = client.chat_many(convs, n=1, **settings)
        still = []
        with open(out / "calls.jsonl", "a") as log:
            for p, [c] in zip(todo, comps):
                pid = p["id"]
                calls[pid] += 1
                items = parse_list(c.text)
                via = "json"
                if not items:
                    items, via = parse_lines(c.text), "lines"
                new = 0
                for s in items:
                    if s not in have[pid] and len(have[pid]) < args.n:
                        have[pid].append(s)
                        new += 1
                log.write(json.dumps({"id": pid, "round": rnd, "parsed": len(items), "new": new, "via": via,
                                      "finish": c.finish_reason, "chars": len(c.text), "text": c.text},
                                     ensure_ascii=False) + "\n")
                if len(have[pid]) >= args.n:
                    with open(path, "a") as f:
                        f.write(json.dumps({"id": pid, "prompt": p["prompt"], "primers": have[pid],
                                            "calls": calls[pid]}, ensure_ascii=False) + "\n")
                else:
                    still.append(p)
        todo = still
        print(f"[selfset] round {rnd}: {len(prompts) - len(todo)}/{len(prompts)} prompts done, "
              f"{time.time() - t0:.0f} s", flush=True)
    if todo:
        print(f"[selfset] NOT DONE after {args.max_rounds} rounds: " +
              ", ".join(f"{p['id']} ({len(have[p['id']])})" for p in todo), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
