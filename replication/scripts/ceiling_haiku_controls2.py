#!/usr/bin/env python3
"""Two more primer-level controls (EXPERIMENT_LOG section 29f), both from the skeptic's open questions after the nudge
control (results/analysis/2026-12-24_nudge_control/):

  set_noavoid  4 INDEPENDENT calls of 16 per prompt with set64's exact SET_TEMPLATE and NO avoid list. set64 differs
               from it only in that calls 2-4 see the pieces already written. Splits "writing many pieces together in
               one reply" from "seeing earlier pieces (the avoid list)". 17 prompts, about 68 calls.
  seeded       64 independent calls per prompt with template_01 plus one random seed word per call that steers the
               angle. No call sees another piece; the only difference between calls is the seed. Tests whether
               independent, stateless calls can be spread out WITHOUT training and WITHOUT coordination (if yes, the
               rule "independent calls need a trained primer" is wrong). 8 of the 17 prompts, 512 calls.

Same Haiku call as every other arm (ceiling_haiku_primers.claude: claude -p, clean context, effort low).

  .venv/bin/python scripts/ceiling_haiku_controls2.py --arm set_noavoid
  .venv/bin/python scripts/ceiling_haiku_controls2.py --arm seeded
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceiling_haiku_primers import (SET_TEMPLATE, TEMPLATE, append, claude, load_prompts,  # noqa: E402
                                   parse_list, read_jsonl)
from eval_noveltybench import eval_primer_messages, load_primer_template  # noqa: E402

IDS17 = [f"curated-{i}" for i in range(3, 100, 6)]
IDS8 = IDS17[::2][:8]  # curated-3, 15, 27, 39, 51, 63, 75, 87: every category

ANCHOR = "\n\nDo not answer the prompt or include example content."
SEED_PARA = ("\n\nSeed word: {seed}. Let this word steer which idea, perspective, or angle your advice explores, even "
             "loosely. Do not mention the seed word itself.")
# 94 everyday nouns from many domains; each prompt gets its own shuffled order (fixed by the prompt id), one per call.
SEED_WORDS = """lantern harbor glacier violin compass orchard ledger furnace meadow ribbon satellite canyon teacup
anchor beehive circus quarry tunnel feather mirror pharmacy volcano archive bicycle cathedral desert ember
fossil garden helmet island jigsaw kettle library magnet nursery oasis parade quilt radar saddle telescope
umbrella vineyard workshop yarn zeppelin attic bakery carnival dungeon elevator factory greenhouse hospital
igloo junkyard kitchen lighthouse marketplace nest observatory pier riverbank schoolyard theater uniform
valley warehouse ballot candle diary engine ferry gravel hammock inkwell jungle keyboard locket monsoon
needle orbit pebble ransom scaffold thimble upholstery vortex wrench yacht prism courtroom tide""".split()


def seeded_template(template):
    assert template.count(ANCHOR) == 1, "template_01 changed; the anchor is missing"
    return template.replace(ANCHOR, SEED_PARA + ANCHOR)  # fill_template replaces literally, so {seed} survives


def write_primers(out_dir, prompts, by_id, n):
    with open(out_dir / "primers.jsonl", "w") as f:
        for p in prompts:
            got = by_id.get(p["id"], [])
            if len(got) >= n:
                f.write(json.dumps({"id": p["id"], "prompt": p["prompt"], "primers": got[:n]},
                                   ensure_ascii=False) + "\n")


def run_seeded(args, out_dir):
    assert len(SEED_WORDS) >= args.n and len(set(SEED_WORDS)) == len(SEED_WORDS)
    template, _ = load_primer_template(TEMPLATE)
    tmpl = seeded_template(template)
    (out_dir / "seeded_template.txt").write_text(tmpl)
    prompts = load_prompts(ids=(args.ids or ",".join(IDS8)).split(","))
    seeds = {p["id"]: random.Random(f"seed:{p['id']}").sample(SEED_WORDS, args.n) for p in prompts}
    (out_dir / "seeds.json").write_text(json.dumps(seeds, indent=1))
    calls = out_dir / "calls.jsonl"
    done = {(r["id"], r["k"]) for r in read_jsonl(calls)}
    jobs = [(p, k) for p in prompts for k in range(args.n) if (p["id"], k) not in done]
    print(f"[seeded] {len(jobs)} calls to make ({len(done)} on disk)", flush=True)

    def one(p, k):
        text = eval_primer_messages(tmpl, p["prompt"])[-1]["content"].replace("{seed}", seeds[p["id"]][k])
        assert "{" not in text.split("Prompt:")[0], "unfilled placeholder"
        y = claude(text, out_dir / "usage.jsonl", f"{p['id']}#{k}", args.effort)
        append(calls, {"id": p["id"], "k": k, "seed": seeds[p["id"]][k], "primer": y})

    t0, n = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        for fut in as_completed([ex.submit(one, p, k) for p, k in jobs]):
            fut.result()
            n += 1
            if n % 100 == 0 or n == len(jobs):
                print(f"[seeded] {n}/{len(jobs)} calls, {time.time() - t0:.0f} s", flush=True)
    by = {}
    for r in read_jsonl(calls):
        by.setdefault(r["id"], {})[r["k"]] = r["primer"]
    write_primers(out_dir, prompts, {pid: [d[k] for k in sorted(d)] for pid, d in by.items()
                                     if len(d) == args.n}, args.n)
    return prompts


def run_set_noavoid(args, out_dir):
    prompts = load_prompts(ids=(args.ids or ",".join(IDS17)).split(","))
    (out_dir / "set_template.txt").write_text(SET_TEMPLATE)
    calls = out_dir / "calls.jsonl"
    n_calls = -(-args.n // args.chunk)

    def need(pid):
        rows = [r for r in read_jsonl(calls) if r["id"] == pid]
        return n_calls - sum(1 for r in rows if r["parsed"] >= args.chunk)

    def one(p, j):
        text = SET_TEMPLATE.format(k=args.chunk, avoid="", original_prompt=p["prompt"])
        y = claude(text, out_dir / "usage.jsonl", f"{p['id']}#call{j}", args.effort)
        items = parse_list(y)
        append(calls, {"id": p["id"], "call": j, "parsed": len(items), "pieces": items[:args.chunk], "raw": y})

    t0 = time.time()
    for rnd in range(6):  # a call that returns fewer than chunk pieces is made again (calls never see each other)
        jobs = [(p, f"{rnd}.{i}") for p in prompts for i in range(max(0, need(p["id"])))]
        if not jobs:
            break
        print(f"[set_noavoid] round {rnd}: {len(jobs)} calls", flush=True)
        with ThreadPoolExecutor(args.concurrency) as ex:
            for fut in as_completed([ex.submit(one, p, j) for p, j in jobs]):
                fut.result()
    by = {}
    for r in read_jsonl(calls):
        if r["parsed"] >= args.chunk and len(by.setdefault(r["id"], [])) < args.n:
            by[r["id"]].extend(r["pieces"])
    write_primers(out_dir, prompts, by, args.n)
    print(f"[set_noavoid] done in {time.time() - t0:.0f} s", flush=True)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["set_noavoid", "seeded"], required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--out_root", default=str(ROOT / "runs" / "ceiling_haiku"))
    args = ap.parse_args()
    out_dir = Path(args.out_root) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = {"seeded": run_seeded, "set_noavoid": run_set_noavoid}[args.arm](args, out_dir)
    (out_dir / "info.json").write_text(json.dumps({"arm": args.arm, "n": args.n, "chunk": args.chunk,
                                                  "ids": [p["id"] for p in prompts], "effort": args.effort,
                                                  "model": "claude-haiku-5-5"}, indent=2))
    got = sum(1 for _ in open(out_dir / "primers.jsonl"))
    print(f"[{args.arm}] {got}/{len(prompts)} prompts complete", flush=True)
    sys.exit(0 if got == len(prompts) else 1)


if __name__ == "__main__":
    main()
