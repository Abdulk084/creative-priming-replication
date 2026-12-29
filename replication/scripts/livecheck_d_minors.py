"""Live check (d): the minors check on real prompts through the real training grader.

  * The first 40 training prompts in the order training would visit them (steps 0 to 4 of the frozen epoch-1
    order of a fresh composition), checked 8 at a time like a training step, timed per batch.
  * The 1 id of data/prepared/discard_ids.json. It is not in train_cp.jsonl, so its text is read from the raw
    Infinite-Chats parquet files the way scripts/prep_data.py does (first user turn of the conversation).
  * MinorsGuard.filter_batch on a step-0 batch in which the discard id stands in for the 8th prompt: it must be
    swapped for the next clean prompt of a substitute pool, and its id appended to a TEMP discard file.
Everything is written into a temporary output dir; the real discard file is only read. Prints ids, verdict labels,
counts and timings only (never prompt text, never grader answers).

Usage: livecheck_d_minors.py <temp_output_dir>
"""

import json
import shutil
import sys
import time
from pathlib import Path

from livecheck_common import ROOT, CallSpy, build_train_judge, dump, train_args

from cp import data as D
from cp.discard import load_discard_ids
from cp.minors_check import MinorsChecker, MinorsGuard


def main():
    out = Path(sys.argv[1])
    assert "runs" not in out.resolve().parts
    out.mkdir(parents=True, exist_ok=True)
    real_discard = ROOT / "data" / "prepared" / "discard_ids.json"
    tmp_discard = out / "discard_ids_copy.json"
    shutil.copyfile(real_discard, tmp_discard)
    args = train_args(out, ["--discard_file", str(tmp_discard)])
    import train_cp

    comp = train_cp.data_composition(args, out)
    rows = train_cp.rows_by_id(args.train_file, comp["train_ids"])
    order = train_cp.epoch_order(len(rows), args.seed, shuffle=True)
    first40 = [rows[i] for i in order[:40]]

    known = sorted(load_discard_ids(real_discard))
    df = D.load_infinite_chats()
    hit = df[df["conversation_id"].astype(str).isin(known)]
    known_rows = [{"id": str(r.conversation_id), "prompt": D.first_user_turn(r.messages)}
                  for r in hit.itertuples(index=False)]
    in_train_file = sorted({r["id"] for r in known_rows} & {str(r["id"]) for r in D.read_jsonl(args.train_file)})

    raw, _, meter = build_train_judge(args)
    spy = CallSpy(raw)
    checker = MinorsChecker(raw, out / "minors_check.jsonl")
    batches = []
    for k in range(5):
        chunk = first40[8 * k:8 * k + 8]
        n0, t = len(spy.calls), time.time()
        verdicts = checker.check([r["id"] for r in chunk], [r["prompt"] for r in chunk])
        calls = spy.calls[n0:]
        batches.append({"step": k, "seconds": round(time.time() - t, 2), "calls": len(calls),
                        "per_call_s": [round(c["s"], 2) for c in calls],
                        "flagged": [i for i, f in verdicts.items() if f]})
    t = time.time()
    n0 = len(spy.calls)
    known_verdicts = checker.check([r["id"] for r in known_rows], [r["prompt"] for r in known_rows])
    known_calls = spy.calls[n0:]

    def label(pid):
        v = checker.verdict(pid)
        return {"flag": v["flag"], "verdict": v["verdict"], "attempts": v["attempts"]}

    labels40 = [label(str(r["id"]))["verdict"] for r in first40]
    report = {
        "n_train_ids": len(rows), "first40_ids": [str(r["id"]) for r in first40],
        "first40_verdict_counts": {v: labels40.count(v) for v in sorted(set(labels40))},
        "first40_flagged": [str(r["id"]) for r in first40 if checker.flagged(str(r["id"]))],
        "first40_attempt_patterns": sorted({"/".join(label(str(r["id"]))["attempts"]) for r in first40}),
        "batches": batches,
        "known_ids": known, "known_found_in_raw": [r["id"] for r in known_rows],
        "known_in_train_cp_jsonl": in_train_file,
        "known_verdicts": {pid: label(pid) for pid in known_verdicts},
        "known_seconds": round(time.time() - t, 2), "known_calls": len(known_calls),
        "providers": sorted({str(c["provider"]) for c in spy.calls}),
        "meter": meter.snapshot(),
    }

    # MinorsGuard on a step-0 batch whose 8th prompt is the known id (as if training had reached it).
    if known_rows:
        guard_rows = first40 + known_rows
        guard_discard = out / "guard_discard_ids.json"  # a fresh temp list, to show the append
        guard_discard.write_text(json.dumps({"note": "livecheck temp", "ids": []}))
        pool = list(range(16, 40))  # prompts of steps 2 to 4 stand in for the substitute pool
        guard = MinorsGuard(checker, guard_rows, pool, out / "minors_substitutions.jsonl",
                            discard_path=guard_discard, discarded=set(), log=lambda m: None)
        batch_ids = [r["id"] for r in first40[:7]] + [known_rows[0]["id"]]
        index = {str(r["id"]): i for i, r in enumerate(guard_rows)}
        inputs = [{"prompt_id": pid, "original_prompt": guard_rows[index[pid]]["prompt"]}
                  for pid in batch_ids for _ in range(args.g_cp)]
        calls_before = checker.n_calls
        new, unreplaced = guard.filter_batch(
            inputs, 0, lambda i: {"prompt_id": str(guard_rows[i]["id"]),
                                  "original_prompt": guard_rows[i]["prompt"]})
        new_ids = [x["prompt_id"] for x in new]
        report["guard"] = {
            "batch_rows": len(inputs), "rows_after": len(new),
            "known_id_rows_after": new_ids.count(known_rows[0]["id"]),
            "substitutions": guard.substitutions(), "unreplaced": sorted(unreplaced),
            "new_grader_calls": checker.n_calls - calls_before,
            "temp_discard_ids_after": json.loads(guard_discard.read_text())["ids"],
            "real_discard_unchanged": sorted(load_discard_ids(real_discard)) == known,
        }
    dump(report)


if __name__ == "__main__":
    main()
