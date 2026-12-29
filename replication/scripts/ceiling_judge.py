#!/usr/bin/env python3
"""Ceiling check, judge and metrics stages: scripts/ceiling_eval.py with one runtime fix, in this process only.

The fix: a 200 reply whose body is not JSON (cut off, or an HTML error page) counts as a transient error and is
retried, the same change as lambda_manual/patches/clients_jsondecode.py, which was applied on the Lambda boxes after
cp_dev_s100's judge crashed with json.JSONDecodeError under load (2026-12-23). cp/clients.py on disk is NOT changed:
it stays frozen while the paused Mac LoRA run and the live ceiling eval processes use it.

classify_error is a module-level function that cp.clients calls by name, so replacing the module attribute changes
every call inside the module. Arguments are exactly scripts/ceiling_eval.py's.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cp.clients as C  # noqa: E402

_original_classify_error = C.classify_error


def classify_error(err):
    if isinstance(err, json.JSONDecodeError):
        return "transient"  # an outage, not an answer (owner rule R3)
    return _original_classify_error(err)


C.classify_error = classify_error

import ceiling_eval  # noqa: E402

if __name__ == "__main__":
    sys.exit(ceiling_eval.main())
