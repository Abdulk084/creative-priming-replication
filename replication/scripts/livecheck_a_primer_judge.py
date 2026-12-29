"""Live check (a): 16 primers from calib/primers_100.jsonl graded by the training grader, built exactly as
scripts/train_cp.py builds it from configs/cp_small_final.yaml. Then a second identical pass that must be served
from the R5 answer cache at cost 0 with zero network calls. Prints ids, counts, providers and costs only.

Usage: livecheck_a_primer_judge.py <temp_output_dir> [n]
"""

import json
import sys
import time
from pathlib import Path

from livecheck_common import ROOT, CallSpy, build_train_judge, dump, percentile, train_args

from cp.judges import parse_primer_judge_scores, primer_judge_messages


def main():
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    assert "runs" not in out.resolve().parts, "use a temp output dir"
    args = train_args(out)
    raw, judge, meter = build_train_judge(args)
    raw.wait_until_ready(timeout=600)  # the free start-up checks, as training runs them
    billed_before = raw.key_usage()  # free GET /key (review fix F8: billed vs ledger)
    spy = CallSpy(raw)
    rows = [json.loads(line) for line in open(ROOT / "calib" / "primers_100.jsonl")][:n]
    convs = [primer_judge_messages(r["prompt"], r["primer"]) for r in rows]

    def one_pass(label):
        before_calls, before = len(spy.calls), meter.snapshot()
        t = time.time()
        # the same call CreativePrimingReward._judge makes on the first attempt (salt 0)
        comps = judge.chat_many(convs, n=1, temperature=args.judge_temperature,
                                max_tokens=args.judge_max_tokens, cache_salt=0)
        dt = time.time() - t
        parsed = [parse_primer_judge_scores(c[0].text) for c in comps]
        d = meter.delta(meter.snapshot(), before)
        new_calls = spy.calls[before_calls:]
        return {"pass": label, "seconds": round(dt, 2), "n": len(comps),
                "n_parsed": sum(p is not None for p in parsed),
                "unparsed_ids": [r["id"] for r, p in zip(rows, parsed) if p is None],
                "finish_reasons": sorted({c[0].finish_reason for c in comps}),
                "network_calls": len(new_calls),
                "providers_seen": sorted({str(c.get("provider")) for c in new_calls}),
                "service_tiers_seen": sorted({str(c.get("service_tier")) for c in new_calls}),
                "served_models": sorted({str(c.get("model")) for c in new_calls}),
                "provider_field_sent": new_calls[0]["sent_provider"] if new_calls else None,
                "meter_delta": d, "cache_hits": judge.cache.hits, "cache_misses": judge.cache.misses,
                "J_values": [None if p is None else round(p["J"], 3) for p in parsed]}

    first = one_pass("first")
    second = one_pass("second (cache)")
    time.sleep(20)  # OpenRouter's billed total can lag the last answers by a few seconds
    billed_after = raw.key_usage()
    ledger = [json.loads(line) for line in open(out / "judge_cost_ledger.jsonl")]
    report = {"judge_url": args.judge_url, "judge_model": args.judge_model, "judge_provider": args.judge_provider,
              "judge_name": args.judge_name, "judge_concurrency": args.judge_concurrency,
              "judge_max_tokens": args.judge_max_tokens, "judge_temperature": args.judge_temperature,
              "ids": [r["id"] for r in rows], "first": first, "second": second,
              "ledger_lines": len(ledger), "ledger_cost_sum": round(sum(r["cost"] or 0 for r in ledger), 8),
              "ledger_providers": sorted({r["provider"] for r in ledger}),
              "cache_file_lines": sum(1 for _ in open(out / "judge_cache.jsonl")),
              "mean_s_per_call": round(sum(c["s"] for c in spy.calls) / max(1, len(spy.calls)), 2),
              "tokens": {"prompt_mean": sum(c["prompt_tokens"] or 0 for c in spy.calls) / max(1, len(spy.calls)),
                         "completion_mean": sum(c["completion_tokens"] or 0 for c in spy.calls)
                         / max(1, len(spy.calls))},
              "n_retries": raw.n_retries, "n_unexpected": meter.snapshot()["n_unexpected"],
              "cache_label": judge.model_label,
              "per_call_s_p50": round(percentile([c["s"] for c in spy.calls if c["ok"]], 50), 2),
              "per_call_s_p95": round(percentile([c["s"] for c in spy.calls if c["ok"]], 95), 2),
              "billed_usd_by_key_usage": None if billed_before is None or billed_after is None
              else round(billed_after - billed_before, 8),
              "n_fatal_retries": raw.n_fatal_retries, "n_rejected": raw.n_rejected}
    # Fresh process view: a new meter and cache read from the files (what a resumed run would see).
    raw2, judge2, meter2 = build_train_judge(args)
    report["reloaded"] = {"meter_cost": round(meter2.snapshot()["cost_usd"], 8),
                          "meter_answers": meter2.snapshot()["n_answers"], "cache_entries": len(judge2.cache)}
    dump(report)


if __name__ == "__main__":
    main()
