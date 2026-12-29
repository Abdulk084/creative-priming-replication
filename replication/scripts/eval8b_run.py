#!/usr/bin/env python3
"""Every stage of the 8B test (runs/eval8b/run_8b.sh; EXPERIMENT_LOG section 29g): scripts/eval_noveltybench.py,
unchanged on disk, with three runtime changes in this process only.

  1. A 200 reply whose body is not JSON counts as a transient error and is retried (same fix as
     scripts/ceiling_judge.py and scripts/eval_patched.py).
  2. Requests to the local 8B answer server (127.0.0.1:8091) are retried without limit, with waits capped at 60 s.
     Why: the default (5 retries, about 8-23 s in all) is shorter than a server restart (about 15-75 s), so one
     out-of-memory restart made chat_many raise and threw away every finished answer of the chunk in flight.
     A server that stays down for good is caught by the driver's progress watchdog instead (review, 2026-12-24).
  3. --cpu_threads N runs the embed and cluster stages on the CPU only (same trick as scripts/ceiling_eval.py).
     With --primers_file the call is handed to scripts/ceiling_eval.py, which also handles --cpu_threads.

Arguments are otherwise exactly eval_noveltybench.py's (plus ceiling_eval.py's --primers_file).
cp/clients.py, scripts/eval_noveltybench.py and scripts/ceiling_eval.py are not modified: the live chain uses them.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cp.clients as C  # noqa: E402

LOCAL_8B = "127.0.0.1:8091"

_original_classify_error = C.classify_error


def classify_error(err):
    if isinstance(err, json.JSONDecodeError):
        return "transient"
    return _original_classify_error(err)


C.classify_error = classify_error


class PatientLocalClient(C.ChatClient):
    """ChatClient that waits out restarts of the local 8B server; every other endpoint keeps the defaults."""

    def __init__(self, base_url="http://127.0.0.1:8080/v1", model="default_model", **kw):
        if LOCAL_8B in str(base_url):
            kw["max_retries"] = None
            kw["max_backoff"] = 60.0
        super().__init__(base_url, model, **kw)


C.ChatClient = PatientLocalClient  # eval_noveltybench imports ChatClient inside each stage, so it gets this class


def cpu_only(threads):
    import torch

    def _off(orig):
        def no():
            return False
        no.__wrapped__ = orig  # torch and transformers look for it on these two functions
        return no

    torch.backends.mps.is_available = _off(torch.backends.mps.is_available)
    torch.cuda.is_available = _off(torch.cuda.is_available)
    torch.set_num_threads(threads)


def main():
    argv = sys.argv[1:]
    if "--primers_file" in argv:
        import ceiling_eval
        sys.argv = [sys.argv[0]] + argv
        return ceiling_eval.main()
    if "--cpu_threads" in argv:
        j = argv.index("--cpu_threads")
        cpu_only(int(argv[j + 1]))
        argv = argv[:j] + argv[j + 2:]
    import eval_noveltybench as E
    return E.main(argv)


if __name__ == "__main__":
    sys.exit(main())
