"""Live check (b): provider pinning. 10 short requests through the training grader client (configs/cp_small_final.yaml)
must each report the pinned provider. Then single requests with deliberately bogus provider pins: the error class
must be "transient" for "no endpoint" (the run would wait, owner rule R3). The check stops each one at its first
retry message instead of waiting. Prints providers, classes, status codes and server messages (no key, no prompts).

Usage: livecheck_b_pinning.py <temp_output_dir>
"""

import sys
from pathlib import Path

from livecheck_common import CallSpy, build_train_judge, dump, train_args

from cp import clients

NEUTRAL = [{"role": "user", "content": "Reply with the single word OK."}]


class StopAtFirstRetry(BaseException):
    """Raised from the client's sleep, so the check ends at the first retry instead of waiting."""


def bogus(args, pin):
    out = Path(args.output_dir)
    client = clients.ChatClient(args.judge_url, args.judge_model, concurrency=1, max_retries=None,
                                max_backoff=args.judge_max_backoff, retry_empty=True, name=f"judge[{pin}]",
                                timeout=120.0, api_key=clients.read_api_key(args.judge_api_key_file),
                                provider=pin, usage=clients.UsageMeter(out / "bogus_ledger.jsonl",
                                                                         expected_provider=pin))
    seen = {}
    orig = client._client.chat.completions.create

    def create(**kw):
        try:
            return orig(**kw)
        except Exception as err:
            status, etype, message, meta = clients._error_details(err)
            seen.update({"exception": type(err).__name__, "status": status, "error_type": etype,
                         "message": client._scrub(message)[:300], "class": clients.classify_error(err),
                         "is_transient": clients.is_transient(err)})
            raise

    client._client.chat.completions.create = create
    slept = []

    def sleep(s):
        slept.append(s)
        raise StopAtFirstRetry()

    client._sleep = sleep
    result = {"pin": pin}
    try:
        client.chat(NEUTRAL, temperature=0.0, max_tokens=4)
        result["outcome"] = "answered (pin accepted?)"
    except StopAtFirstRetry:
        result["outcome"] = f"transient: client logged a retry and would wait {slept[0]:.1f} s (stopped here)"
    except clients.FatalRequestError as err:
        result["outcome"] = "FatalRequestError"
        result["fatal_message"] = str(err)[:400]
    result.update(seen)
    result["n_retries"] = client.n_retries
    return result


def main():
    out = Path(sys.argv[1])
    args = train_args(out)
    raw, judge, meter = build_train_judge(args)
    spy = CallSpy(raw)
    before = meter.snapshot()
    comps = raw.chat_many([NEUTRAL] * 10, n=1, temperature=0.0, max_tokens=4)
    calls = spy.calls
    report = {"pin": args.judge_provider,
              "ten": {"n_calls": len(calls), "providers": [c["provider"] for c in calls],
                      "service_tiers": [c["service_tier"] for c in calls],
                      "served_models": sorted({c["model"] for c in calls}),
                      "all_ok": all(c["ok"] for c in calls), "answers_nonempty": sum(bool(c[0].text) for c in comps),
                      "meter_delta": meter.delta(meter.snapshot(), before),
                      "seconds": [round(c["s"], 2) for c in calls]}}
    report["bogus"] = [bogus(args, pin) for pin in ("deepinfra/bogus-endpoint", "no-such-provider-xyz", "openai")]
    dump(report)


if __name__ == "__main__":
    main()
