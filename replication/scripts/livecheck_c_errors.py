"""Live check (c): error classes against the real OpenRouter API.

  1. A deliberately wrong key (a fake string, NOT derived from the real key): does GET /models (wait_until_ready)
     notice it, and does a chat request give FatalRequestError with a message that holds no key?
  2. A bogus model id with the real key: FatalRequestError (not a wait)?
  3. Review fix F5: a key that goes bad in the middle of a run. One real tiny request succeeds, then the client's
     key is swapped for the fake one: the 401 must be retried (fatal_retries, waits recorded, not slept), then the
     free GET /key check (with the fake key) rejects it too, and the run stops with FatalRequestError. One paid
     request of a few tokens.
Both use the training grader settings of configs/cp_small_final.yaml (URL, provider pin). Prints classes, status
codes and server messages only.

Usage: livecheck_c_errors.py <temp_dir>
"""

import sys
from pathlib import Path

from livecheck_common import KEY_FILE, dump, train_args

from cp import clients

# A fake key of the right shape. It is a fixed string; it is not derived from the real key in any way.
FAKE_KEY = "sk-or-v1-" + "0123456789abcdef" * 4
NEUTRAL = [{"role": "user", "content": "Reply with the single word OK."}]


class StopAtFirstRetry(BaseException):
    pass


def attempt(client, what):
    out = {"what": what}
    slept = []

    def sleep(s):
        slept.append(s)
        raise StopAtFirstRetry()

    client._sleep = sleep
    try:
        if what == "wait_until_ready":
            client.wait_until_ready(timeout=None)
        else:
            client.chat(NEUTRAL, temperature=0.0, max_tokens=4)
        out["outcome"] = "OK (no error)"
    except StopAtFirstRetry:
        out["outcome"] = "transient (would wait)"
    except clients.FatalRequestError as err:
        out["outcome"] = "FatalRequestError"
        out["message"] = str(err)
    return out


def main():
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    args = train_args(tmp / "train_out")
    real_key = clients.read_api_key(KEY_FILE)
    fake_file = tmp / "fake_key"
    fake_file.write_text(FAKE_KEY + "\n")
    fake_file.chmod(0o600)
    report = {}

    fake = clients.ChatClient(args.judge_url, args.judge_model, max_retries=None, retry_empty=True, name="judge",
                              api_key=clients.read_api_key(fake_file), provider=args.judge_provider, timeout=120.0)
    report["fake_key"] = [attempt(fake, "wait_until_ready"), attempt(fake, "chat")]
    for r in report["fake_key"]:
        msg = r.get("message", "")
        r["message_contains_fake_key"] = FAKE_KEY in msg
        r["message_contains_real_key"] = real_key in msg

    bad_model = clients.ChatClient(args.judge_url, "meta-llama/no-such-model-livecheck", max_retries=None,
                                   retry_empty=True, name="judge", api_key=real_key, provider=args.judge_provider,
                                   timeout=120.0)
    report["bogus_model"] = [attempt(bad_model, "wait_until_ready"), attempt(bad_model, "chat")]
    for r in report["bogus_model"]:
        r["message_contains_real_key"] = real_key in r.get("message", "")

    # The start-up pin check (free GETs) for the two real configurations and one bogus pin.
    pins = [(args.judge_model, args.judge_provider), ("qwen/qwen3-235b-a22b-2507", "deepinfra/fp8"),
            (args.judge_model, "deepinfra/bogus-endpoint")]
    report["preflight_pins"] = []
    for model, pin in pins:
        c = clients.ChatClient(args.judge_url, model, max_retries=None, name="judge", api_key=real_key,
                               provider=pin, timeout=120.0)
        r = attempt(c, "wait_until_ready")
        r.update({"model": model, "pin": pin, "preflight_on": c.preflight})
        report["preflight_pins"].append(r)
    local = clients.ChatClient("http://127.0.0.1:8091/v1", "default_model")
    report["preflight_auto_off_for_local_server"] = not local.preflight

    # 3. Mid-run key failure (second look).
    mid = clients.ChatClient(args.judge_url, args.judge_model, max_retries=None, retry_empty=True, name="judge",
                             api_key=real_key, provider=args.judge_provider, timeout=120.0)
    waits = []
    mid._sleep = waits.append
    r = {"openrouter_auto": mid.openrouter}
    first = mid.chat(NEUTRAL, temperature=0.0, max_tokens=4)
    r["first_request_ok"] = bool(first) and first[0].finish_reason is not None
    mid._client.api_key = FAKE_KEY  # the key goes bad: the SDK now sends the fake key
    try:
        mid.chat(NEUTRAL, temperature=0.0, max_tokens=4)
        r["outcome"] = "OK (no error)"
    except clients.FatalRequestError as err:
        r["outcome"] = "FatalRequestError"
        r["message"] = str(err)
        r["message_contains_fake_key"] = FAKE_KEY in str(err)
        r["message_contains_real_key"] = real_key in str(err)
    r["n_fatal_retries"] = mid.n_fatal_retries
    r["recorded_waits_s"] = [round(w, 1) for w in waits]
    report["mid_run_key_failure"] = r
    del real_key
    dump(report)


if __name__ == "__main__":
    main()
