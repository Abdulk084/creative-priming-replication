"""Shared helpers for the live OpenRouter checks (scripts/livecheck_*.py).

These scripts make REAL, paid calls. They print ids, counts, providers, costs and timings only: never the API
key and never prompt texts. The key is read at run time by cp.clients.read_api_key, inside this process, and
goes only into the HTTP client (or one Authorization header for the credits check).
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cp import clients  # noqa: E402

KEY_FILE = os.path.expanduser("~/.config/openrouter/key")
TRAIN_CONFIG = ROOT / "configs" / "cp_small_final.yaml"
EVAL_CONFIG = ROOT / "configs" / "eval_paper_judge.yaml"


def credits():
    """{"total_credits", "total_usage"} of the account, from GET /api/v1/credits (falls back to GET /api/v1/key,
    whose "usage" is this key's spend). Only numbers are returned; the key never leaves the header."""
    key = clients.read_api_key(KEY_FILE)
    out = {}
    for url in ("https://openrouter.ai/api/v1/credits", "https://openrouter.ai/api/v1/key"):
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8")).get("data") or {}
        except urllib.error.HTTPError as err:
            out[url.rsplit("/", 1)[-1] + "_http_status"] = err.code
            continue
        if url.endswith("/credits"):
            out["total_credits"] = data.get("total_credits")
            out["total_usage"] = data.get("total_usage")
        else:
            out["key_usage"] = data.get("usage")
            out["key_limit"] = data.get("limit")
            out["key_limit_remaining"] = data.get("limit_remaining")
    del key
    return out


def train_args(output_dir, extra=()):
    """train_cp.py's args from configs/cp_small_final.yaml, with output_dir pointed at a temp folder."""
    import train_cp

    return train_cp.parse_args(["--config", str(TRAIN_CONFIG), "--output_dir", str(output_dir), *extra])


def build_train_judge(args):
    """The training grader exactly as scripts/train_cp.py _main() builds it (train_cp.make_judge: UsageMeter with
    the ledger in output_dir, ChatClient with the key file and provider pin, then the R5 answer cache with the full
    grader label). Returns (raw ChatClient, CachedChatClient, UsageMeter)."""
    import train_cp

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw, cached, meter, _ = train_cp.make_judge(args, out, clients)
    return raw, cached, meter


class CallSpy:
    """Wraps a ChatClient's SDK create() to count real network calls and record the provider, the served model,
    the service tier and the wall time of each answer (no text)."""

    def __init__(self, client):
        self.client = client
        self.calls = []
        self._orig = client._client.chat.completions.create
        client._client.chat.completions.create = self._create

    def _create(self, **kwargs):
        t = time.time()
        try:
            resp = self._orig(**kwargs)
        except Exception as err:
            self.calls.append({"ok": False, "s": time.time() - t, "error": type(err).__name__})
            raise
        usage = getattr(resp, "usage", None)
        self.calls.append({"ok": True, "s": time.time() - t, "provider": getattr(resp, "provider", None),
                           "model": getattr(resp, "model", None),
                           "service_tier": getattr(resp, "service_tier", None),
                           "cost": getattr(usage, "cost", None) if usage is not None else None,
                           "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
                           "completion_tokens": getattr(usage, "completion_tokens", None)
                           if usage is not None else None,
                           "sent_provider": (kwargs.get("extra_body") or {}).get("provider")})
        return resp


def percentile(values, q):
    import numpy as np

    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def dump(obj):
    print(json.dumps(obj, indent=1, default=str), flush=True)
