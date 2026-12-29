"""Live check (f): latency of the training grader, as one training step uses it.

For each concurrency (8 and 16): first the minors check of 8 new training prompts (one step's batch), then 64
primer-judge calls (one step: 8 prompts x 8 primers) with the real judge prompt, greedy, max_tokens 4096, exactly as
CreativePrimingReward asks them (raw client, no answer cache, so every call is a real request). Reports p50 / p95
seconds per call, the wall time (makespan) of each stage, retries and cost. Primers come from
calib/primers_100.jsonl (calibration primers of the untrained policy). Prints ids, counts and timings only.

Usage: livecheck_f_latency.py <temp_output_dir> [concurrencies, default 8,16] [n_judge, default 64]
"""

import json
import sys
import time
from pathlib import Path

from livecheck_common import ROOT, CallSpy, build_train_judge, dump, percentile, train_args

from cp.judges import parse_primer_judge_scores, primer_judge_messages
from cp.minors_check import MinorsChecker


def r(x, nd=1):
    return None if x is None else round(x, nd)


def main():
    out = Path(sys.argv[1])
    concs = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "8,16").split(",")]
    n_judge = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    assert "runs" not in out.resolve().parts
    import train_cp

    calib = [json.loads(line) for line in open(ROOT / "calib" / "primers_100.jsonl")]
    report = {"n_judge": n_judge, "runs": []}
    for k, conc in enumerate(concs):
        args = train_args(out / f"c{conc}", ["--judge_concurrency", str(conc)])
        comp = train_cp.data_composition(args, out / f"c{conc}")
        rows = train_cp.rows_by_id(args.train_file, comp["train_ids"])
        order = train_cp.epoch_order(len(rows), args.seed, shuffle=True)
        minors_rows = [rows[i] for i in order[40 + 8 * k:48 + 8 * k]]  # not checked by livecheck (d)
        raw, _, meter = build_train_judge(args)
        spy = CallSpy(raw)
        m0 = meter.snapshot()
        checker = MinorsChecker(raw, Path(args.output_dir) / "minors_check.jsonl")
        t = time.time()
        flags = checker.check([r["id"] for r in minors_rows], [r["prompt"] for r in minors_rows])
        minors_wall = time.time() - t
        minors_calls = list(spy.calls)
        m1 = meter.snapshot()
        start = 16 + 18 * k  # primers 16..79 at the first concurrency, 34..97 at the second (wraps if needed)
        picked = [calib[(start + i) % len(calib)] for i in range(n_judge)]
        convs = [primer_judge_messages(r["prompt"], r["primer"]) for r in picked]
        t = time.time()
        comps = raw.chat_many(convs, n=1, temperature=args.judge_temperature, max_tokens=args.judge_max_tokens)
        judge_wall = time.time() - t
        judge_calls = spy.calls[len(minors_calls):]
        (Path(args.output_dir) / "walls.json").write_text(json.dumps({"minors_wall_s": minors_wall,
                                                                     "judge_wall_s": judge_wall}))
        okc = [c for c in judge_calls if c["ok"]]
        lat = [c["s"] for c in okc]
        with open(Path(args.output_dir) / "calls.jsonl", "w") as f:  # timings only, no text
            for c in spy.calls:
                f.write(json.dumps({x: c.get(x) for x in ("ok", "s", "error", "provider", "service_tier",
                                                          "prompt_tokens", "completion_tokens", "cost")}) + "\n")
        parsed = [parse_primer_judge_scores(c[0].text) for c in comps]
        d_judge = meter.delta(meter.snapshot(), m1)
        report["runs"].append({
            "concurrency": conc,
            "minors": {"ids": [str(r["id"]) for r in minors_rows], "flagged": [i for i, f in flags.items() if f],
                       "wall_s": round(minors_wall, 2), "calls": len(minors_calls),
                       "failed_attempts": sum(not c["ok"] for c in minors_calls),
                       "p50_s": r(percentile([c["s"] for c in minors_calls if c["ok"]], 50), 2),
                       "p95_s": r(percentile([c["s"] for c in minors_calls if c["ok"]], 95), 2),
                       "cost": round(meter.delta(m1, m0)["cost_usd"], 8)},
            "judge": {"attempts": len(judge_calls), "ok": len(lat), "wall_s": round(judge_wall, 1),
                      "p50_s": r(percentile(lat, 50)), "p95_s": r(percentile(lat, 95)),
                      "min_s": r(min(lat, default=None)), "max_s": r(max(lat, default=None)),
                      "failed_attempts": len(judge_calls) - len(okc),
                      "failed_kinds": sorted({str(c.get("error")) for c in judge_calls if not c["ok"]}),
                      "completion_tokens_p50": percentile([c["completion_tokens"] for c in okc], 50),
                      "completion_tokens_p95": percentile([c["completion_tokens"] for c in okc], 95),
                      "tokens_per_s_per_stream_p50": r(percentile(
                          [c["completion_tokens"] / c["s"] for c in okc if c["s"] > 0], 50)),
                      "n_parsed": sum(p is not None for p in parsed), "finish_reasons": sorted(
                          {c[0].finish_reason for c in comps}),
                      "cost": round(d_judge["cost_usd"], 8), "providers": d_judge["providers"],
                      "service_tiers": sorted({str(c.get("service_tier")) for c in okc})},
            "retries": raw.n_retries,
            "step_estimate_s": round(minors_wall + judge_wall, 1),
        })
        dump(report["runs"][-1])


if __name__ == "__main__":
    main()
