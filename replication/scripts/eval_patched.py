#!/usr/bin/env python3
"""scripts/eval_noveltybench.py, unchanged, with the same runtime fix as scripts/ceiling_judge.py (a 200 reply whose
body is not JSON is a transient error and is retried), for runs that read no primers file, such as the one-call lists
arm (scripts/ceiling_vs.py writes its generations.jsonl; this runs the embed, cluster, judge and metrics stages).
cp/clients.py on disk is not changed. Arguments are exactly eval_noveltybench.py's."""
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
        return "transient"
    return _original_classify_error(err)


C.classify_error = classify_error

import eval_noveltybench as E  # noqa: E402

if __name__ == "__main__":
    sys.exit(E.main(sys.argv[1:]))
