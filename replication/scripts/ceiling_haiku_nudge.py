#!/usr/bin/env python3
"""Control arm "nudge" (EXPERIMENT_LOG section 29e): is the set64 gain from COORDINATION (each call sees the pieces
already written) or just from the INSTRUCTION to be different?

The paper-check verifier pointed out that set64 mixes two things: it shows Haiku the earlier pieces (coordination)
and tells it to make every piece point somewhere different (instruction). This arm keeps the instruction and removes
the coordination: 64 independent Haiku calls per prompt, as in indep, with template_01 plus one added paragraph that
carries set64's "be different" request for a single piece. No call sees any other piece.

Reading, with primer-set Vendi on the same prompts: nudge near indep (1.60) means the instruction alone does
nothing and the gain is coordination; nudge near set64 (4.64) means the instruction alone is enough.

Same Haiku call as the other arms (scripts/ceiling_haiku_primers.claude: claude -p, clean context, effort low).
Default prompts: the 17 spread over all categories used by the backend control (curated-3, 9, ..., 99).

  .venv/bin/python scripts/ceiling_haiku_nudge.py
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceiling_haiku_primers import TEMPLATE, append, claude, load_prompts, read_jsonl  # noqa: E402
from eval_noveltybench import eval_primer_messages, load_primer_template  # noqa: E402

ANCHOR = "\n\nDo not answer the prompt or include example content."
NUDGE = ("\n\nYour advice will be given, alone, to a separate model that answers the prompt once, and many other "
         "pieces of advice are being written for this same prompt. Make yours point toward a substantively different "
         "idea, perspective, or angle from the ones most advice for this prompt would suggest.")
DEFAULT_IDS = ",".join(f"curated-{i}" for i in range(3, 100, 6))


def nudge_template(template):
    assert template.count(ANCHOR) == 1, "template_01 changed; the nudge anchor is missing"
    return template.replace(ANCHOR, NUDGE + ANCHOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ids", default=DEFAULT_IDS)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--out_dir", default=str(ROOT / "runs" / "ceiling_haiku" / "nudge"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    template, _ = load_primer_template(TEMPLATE)
    tmpl = nudge_template(template)
    (out_dir / "nudge_template.txt").write_text(tmpl)
    prompts = load_prompts(ids=args.ids.split(","))
    (out_dir / "info.json").write_text(json.dumps({
        "arm": "nudge", "n": args.n, "ids": [p["id"] for p in prompts], "effort": args.effort,
        "what": "independent Haiku calls, template_01 plus a be-different paragraph; no call sees another piece"},
        indent=2))
    calls_path = out_dir / "calls.jsonl"
    done = {(r["id"], r["k"]) for r in read_jsonl(calls_path)}
    jobs = [(p, k) for p in prompts for k in range(args.n) if (p["id"], k) not in done]
    print(f"[nudge] {len(jobs)} calls to make ({len(done)} on disk)", flush=True)

    def one(p, k):
        y = claude(eval_primer_messages(tmpl, p["prompt"])[-1]["content"], out_dir / "usage.jsonl", f"{p['id']}#{k}", args.effort)
        append(calls_path, {"id": p["id"], "k": k, "primer": y})

    t0, n = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        for fut in as_completed([ex.submit(one, p, k) for p, k in jobs]):
            fut.result()
            n += 1
            if n % 100 == 0 or n == len(jobs):
                print(f"[nudge] {n}/{len(jobs)} calls, {time.time() - t0:.0f} s", flush=True)
    by_id = {}
    for r in read_jsonl(calls_path):
        by_id.setdefault(r["id"], {})[r["k"]] = r["primer"]
    with open(out_dir / "primers.jsonl", "w") as f:
        for p in prompts:
            got = by_id.get(p["id"], {})
            if len(got) == args.n:
                f.write(json.dumps({"id": p["id"], "prompt": p["prompt"],
                                    "primers": [got[k] for k in range(args.n)]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
