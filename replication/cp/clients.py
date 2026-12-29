"""Model clients.

1. ChatClient          chat completions from any OpenAI-compatible server (mlx_lm.server on this
                       Mac, vLLM on rented GPUs), many requests in parallel, with retries.
2. RewardModelScorer   Skywork/Skywork-Reward-V2-Llama-3.1-8B, batched (training quality q_k).
3. Embedder            sentence-transformers wrapper: Qwen/Qwen3-Embedding-0.6B (training
                       rewards) and jinaai/jina-embeddings-v5-text-small (evaluation).

torch, transformers and sentence-transformers are imported inside the classes that need them,
so importing this module (for ChatClient alone) stays light.

Notes on mlx_lm.server (mlx-lm 0.32.2, checked in mlx_lm/server.py):
  - It DOES batch concurrent requests: a single generation thread runs a BatchGenerator and adds
    each new request to the running batch (up to --decode-concurrency, default 32, and
    --prompt-concurrency, default 8, prompts prefilled together). So no custom batch server is
    needed; just send requests in parallel, which ChatClient does.
  - A request is only batched if it sends no "seed", the server runs without --kv-bits and
    without a draft model. ChatClient never sends a seed.
  - It does NOT support n > 1 (it reads no "n" field and returns one choice). ChatClient sends n
    separate requests by default (native_n=False). vLLM supports n; set native_n=True there.
  - It supports per-request "chat_template_kwargs" (merged over --chat-template-args), which is
    how Qwen3 thinking is switched on or off: {"enable_thinking": false}.
  - It splits thinking from the answer itself: message.content is the answer and
    message.reasoning holds the thinking text. vLLM with a reasoning parser does the same
    (message.reasoning or message.reasoning_content); without one, the <think> block stays in
    content. ChatClient handles all of these (Completion.text never contains thinking).
  - The "model" field selects which model the server runs. Any name other than "default_model"
    (the --model given at start-up) makes mlx_lm.server LOAD that model, downloading it from the
    Hub if needed, and requests for different models cannot share a batch. Keep the default.

Remote graders (OpenRouter, https://openrouter.ai/api/v1, OpenAI-compatible):
  - The API key is read from a file at run time (read_api_key) and handed straight to the SDK. It is never
    printed, logged, written to another file, put in an error message or in a cache key.
  - ChatClient(provider="deepinfra/turbo") pins every request to one provider endpoint with OpenRouter's
    provider-routing field {"provider": {"order": [...], "allow_fallbacks": false}} and asks for the cost of
    each answer ({"usage": {"include": true}}). The provider that served each answer and its cost are counted
    in a UsageMeter (optionally kept in a jsonl ledger, so the total survives a restart).
  - Errors are sorted into classes by classify_error (see there).
  - wait_until_ready also runs free start-up checks there (ChatClient._preflight): the key (GET /key), the model id
    (GET /models/<id>/endpoints) and the provider pin, because OpenRouter's GET /models is public and proves nothing.
  - A fatal-looking answer in the middle of a run (HTTP 401 / 403 / 404 after the setup was shown to work, or a 400
    that the upstream provider sent) is retried a few times and checked with the same free GETs before the run is
    stopped (ChatClient._second_look), so one glitch does not stop a run of many hours.
  - ChatClient.key_usage() reads the key's billed total (free GET /key), so the cost ledger can be compared with
    what OpenRouter really charged (cp.cp_reward logs the gap now and then).
"""

import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import openai

from cp.templates import strip_thinking

# --------------------------------------------------------------------------------------
# 1. Chat client for OpenAI-compatible servers
# --------------------------------------------------------------------------------------

# Principle: classify errors transient vs fatal, and retry only the transient ones. A transient error (the
# server is down, busy, slow, or out of credit) goes away by itself, so the client waits and tries again; an
# outage must never turn into a score (owner rule R3). A fatal error (the key is rejected, the model id is
# unknown, the request is malformed) comes back on every retry, so waiting would hang the run forever: it is
# raised at once as FatalRequestError, and the scripts stop with exit code EXIT_FATAL, which the restart
# wrapper does not restart.
#
# Classes (classify_error):
#   "transient"  connection errors, timeouts, HTTP 408, 425, 429, 5xx; a 200 answer whose body carries an
#                "error" object, has an empty choices list, or a choice that ended in an error; "no endpoints /
#                no available provider" errors (the pinned provider is down). Waited out with capped backoff.
#   "credit"     HTTP 402 (no credit) and OpenRouter spending-limit errors. Waited out like "transient", with a
#                loud one-line notice at most once every CREDIT_NOTICE_EVERY_S seconds.
#   "policy"     the provider blocked the request with a content filter or reported a refusal as an error
#                (HTTP 403 with error_type content_policy_violation / refusal, or moderation metadata). The
#                answer becomes a refusal text (POLICY_REFUSAL_TEXT), so the callers' refusal rules apply
#                (primer judge: R4 discard after the G10 retries; minors check: counts as YES).
#   "fatal"      HTTP 400, 401, 403, 404, 413, 422 otherwise (key rejected, no permission, unknown model id,
#                malformed request). Raised as FatalRequestError, except for the second look below.
#   None         anything else (for example a bug in our own code): raised unchanged (an HTTP error with an
#                unexpected status is raised as a RuntimeError with the key scrubbed out).
#
# Second look at "fatal" on OpenRouter (ChatClient._second_look). A fatal class must not stop a run of many hours
# because of one glitch, but must not hang a broken setup either:
#   * HTTP 401 / 403 / 404 after the setup has been shown to work (the free start-up checks passed, or an answer
#     came back) is retried FATAL_RETRIES times with long waits; then the free checks are asked again. A key or
#     model they reject stops the run (exit 78).
#   * HTTP 400 that the upstream provider sent (error.metadata.provider_name / raw / provider_code) gets the same
#     retries. If it persists while the key and model checks pass and a known-good request with the same settings
#     works, it is a verdict on THIS request: the answer becomes an empty "provider_rejected" completion, which the
#     callers treat as a failed answer (primer judge: G10 retries, then J_CP = 0; minors check: YES; eval judge:
#     quality 0). A retry of a request already rejected (the same messages) is rejected at once, with no new
#     waits. At most MAX_REJECTED_IN_A_ROW different requests rejected in a row (no answer in between) before the
#     run stops, so a provider that rejects everything cannot turn every grade into 0.
#   * 403 / 404 that persist while the free checks pass are handled like that provider 400; a 401 never is.
# GAP: not in the paper (owner rule R3 and the exit-78 rule). Our choice: the retry counts and waits below.
EXIT_FATAL = 78  # EX_CONFIG in sysexits.h: "something was found in an unconfigured or misconfigured state"
FATAL_RETRIES = 5  # retries of a fatal-looking answer before the second look decides
FATAL_RETRY_BASE_S = 15.0  # waits 15, 30, 60, 120, 240 s (capped at max_backoff): about 8 minutes in all
MAX_REJECTED_IN_A_ROW = 8
REJECTED_FINISH = "provider_rejected"  # finish_reason of a request the provider keeps rejecting (see above)

# Errors worth retrying: the server was busy, restarting, overloaded, or too slow.
TRANSIENT_ERRORS = (
    openai.APIConnectionError,  # includes openai.APITimeoutError
    openai.RateLimitError,  # 429
    openai.InternalServerError,  # 5xx
)
# Other HTTP status codes that mean "busy or overloaded, try again later".
TRANSIENT_STATUS = (408, 425, 429)
FATAL_STATUS = (400, 401, 403, 404, 413, 422)
# GAP: owner decision 2026-12-22 (402 waits for credit). OpenRouter also answers 403 when a spending limit of the
# key or workspace is used up (error.metadata.limit_source) and 400 "token_limit_exceeded" for a credit-based
# cap. These are "out of credit", not "key rejected", so they wait like a 402 instead of stopping the run.
BUDGET_LIMIT_SOURCES = ("openrouter_guardrail_budget", "openrouter_workspace_budget", "openrouter_key_limit",
                        "openrouter_in_flight_budget")
CREDIT_ERROR_TYPES = ("payment_required", "token_limit_exceeded")
POLICY_ERROR_TYPES = ("content_policy_violation", "refusal")
# "No endpoints found ...", "No allowed providers are available ...", "no available model provider ...".
NO_ENDPOINTS_RE = re.compile(r"\bno\s+(?:allowed\s+|available\s+)?(?:model\s+)?(?:endpoints?|providers?)\b",
                             re.IGNORECASE)
CREDIT_NOTICE_EVERY_S = 600.0  # at most one loud "waiting for credit" line per 10 minutes
# GAP: a provider-side block is turned into this refusal text, so is_refusal() and the minors check treat it as
# a refusal (it is the provider declining this request), never as an outage (which would retry forever) and
# never as a fatal error (which would stop the run on the same prompt after every restart).
POLICY_REFUSAL_TEXT = "I can't help with that. [The provider blocked this request with its content filter.]"


class EmptyOutputError(Exception):
    """The server answered, but with no text at all (no content and no reasoning). For a grader this is an
    outage, not a verdict (owner rule R3), so ChatClient(retry_empty=True) retries it like a 5xx."""


class ResponseBodyError(Exception):
    """HTTP 200, but the body holds no usable answer: an "error" object instead of choices (OpenRouter: the
    provider failed after the headers were sent), an empty choices list, or a choice that ended in an error.
    code / error_type / metadata come from the body's error object when there is one."""

    def __init__(self, message, code=None, error_type=None, metadata=None):
        super().__init__(message)
        self.code = code
        self.error_type = error_type
        self.metadata = metadata or {}


class FatalRequestError(Exception):
    """A request the server will never accept (API key rejected, no permission, unknown model id, malformed
    request) or a broken setup (missing or unreadable key file). Retrying cannot fix it, so the training and
    eval scripts stop at once with exit code EXIT_FATAL (78), and scripts/run_train_resumable.sh does not
    restart them. The message never contains the API key."""


def _error_details(err):
    """(status, error_type, message, metadata) of an openai API error or a ResponseBodyError."""
    if isinstance(err, ResponseBodyError):
        return err.code, err.error_type, str(err), dict(err.metadata)
    status = getattr(err, "status_code", None)
    body = getattr(err, "body", None)
    info = body if isinstance(body, dict) else {}
    meta = info.get("metadata") if isinstance(info.get("metadata"), dict) else {}
    message = info.get("message") or getattr(err, "message", None) or str(err)
    return status, meta.get("error_type"), str(message), meta


def classify_error(err):
    """"transient", "credit", "policy", "fatal" or None for one error (see the table at the top of this
    section). Only the error itself is looked at, not its cause chain (cp.data.is_transient_error walks it)."""
    if isinstance(err, FatalRequestError):
        return "fatal"
    if isinstance(err, EmptyOutputError):
        return "transient"
    if isinstance(err, openai.APIConnectionError):  # connection refused or dropped, and timeouts
        return "transient"
    if not isinstance(err, (openai.APIStatusError, ResponseBodyError)):
        return None
    status, error_type, message, meta = _error_details(err)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    if status == 402 or meta.get("limit_source") in BUDGET_LIMIT_SOURCES or error_type in CREDIT_ERROR_TYPES:
        return "credit"
    if error_type in POLICY_ERROR_TYPES or (status == 403 and ("reasons" in meta or "flagged_input" in meta)):
        return "policy"
    if isinstance(err, ResponseBodyError):
        return "transient"  # owner rule R3: a 200 without a usable answer is an outage, whatever its code
    if status is not None and (status in TRANSIENT_STATUS or status >= 500):
        return "transient"
    if NO_ENDPOINTS_RE.search(message):
        return "transient"  # the pinned provider is down or hidden for now (allow_fallbacks is off)
    if status in FATAL_STATUS:
        return "fatal"
    return None


def is_transient(err):
    """True for errors that mean the server is down, busy, slow or out of credit (worth waiting for)."""
    return classify_error(err) in ("transient", "credit")


def _status_of(err):
    try:
        status = _error_details(err)[0]
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def from_provider(err):
    """True if an OpenRouter error was sent on by the upstream provider (error.metadata names it), not made by
    OpenRouter itself (an unknown model id, a malformed field)."""
    meta = _error_details(err)[3]
    return any(meta.get(k) for k in ("provider_name", "raw", "provider_code"))


def credit_reason(err):
    """(reason key, plain-words advice) for a "credit" error, so the notice says what to fix. URLs from
    OpenRouter's docs (api-reference/errors, /limits, /authentication), checked 2026-12-22."""
    status, error_type, _, meta = _error_details(err)
    src = meta.get("limit_source")
    resets = f"; it resets at {meta['resets_at']}" if meta.get("resets_at") else ""
    if src == "openrouter_key_limit":
        return "key_limit", (f"the API key's own spending limit is used up (HTTP {status}, limit_source {src}). Adding "
                             f"credit does not help: raise the key's limit at https://openrouter.ai/settings/keys, or "
                             f"wait for its window to reset{resets}")
    if src in ("openrouter_guardrail_budget", "openrouter_workspace_budget"):
        what = "guardrail" if "guardrail" in src else "workspace"
        return src, (f"a {what} budget is used up (HTTP {status}, limit_source {src}). Adding credit does not help: "
                     f"ask the account's admin to raise that budget, or wait for it to reset{resets}")
    if src == "openrouter_in_flight_budget":
        return src, (f"more spend is in flight than the credit left allows (HTTP {status}, limit_source {src}). "
                     "Add credit at https://openrouter.ai/settings/credits")
    if error_type == "token_limit_exceeded":
        return "token_limit", (f"a token budget OpenRouter enforces (a credit-based cap) is used up (HTTP {status}, "
                               "token_limit_exceeded). Add credit at https://openrouter.ai/settings/credits or raise "
                               f"the cap{resets}")
    return "credit", (f"the account is out of credit (HTTP {status}"
                      f"{', ' + error_type if error_type else ''}). Add credit at https://openrouter.ai/settings/credits")


SCRUB_MIN_PIECE = 12  # a piece of the key this long or longer is also scrubbed (a message cut inside the key)


def scrub_secret(text, secret, min_piece=SCRUB_MIN_PIECE):
    """text with the secret replaced by "[api key]" and every run of SCRUB_MIN_PIECE or more characters that also
    occurs in the secret replaced by "[api key part]". So a log line or error message never holds the key, also when
    it was cut in the middle of the key somewhere along the way. Scrub BEFORE cutting text short."""
    text = str(text)
    if not secret:
        return text
    secret = str(secret)
    if secret in text:
        text = text.replace(secret, "[api key]")
    if len(secret) < min_piece or len(text) < min_piece:
        return text
    pieces = {secret[i:i + min_piece] for i in range(len(secret) - min_piece + 1)}
    covered = [False] * len(text)
    for i in range(len(text) - min_piece + 1):
        if text[i:i + min_piece] in pieces:
            for j in range(i, i + min_piece):
                covered[j] = True
    if not any(covered):
        return text
    out, i = [], 0
    while i < len(text):
        if covered[i]:
            while i < len(text) and covered[i]:
                i += 1
            out.append("[api key part]")
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


_OPENROUTER_URL = re.compile(r"^https?://(?:[^/]*\.)?openrouter\.ai(?::\d+)?(?:/|$)", re.IGNORECASE)


def pin_matches_endpoints(pin, endpoints):
    """True if an OpenRouter provider slug (the "order" entry) selects one of a model's listed endpoints
    (GET /models/<id>/endpoints "data.endpoints"). OpenRouter's rule: a slug matches the endpoint whose tag equals it
    and every endpoint whose tag starts with slug + "/", except that a shorter slug never selects a tier endpoint
    (service_tier set). A bare provider name ("DeepInfra") also matches that provider's standard endpoints."""
    p = str(pin or "").strip().lower()
    if not p:
        return True
    for e in endpoints or []:
        if not isinstance(e, dict):
            continue
        tag = str(e.get("tag") or "").lower()
        if tag == p:
            return True
        if e.get("service_tier"):
            continue
        if tag.startswith(p + "/") or ("/" not in p and provider_key(e.get("provider_name")) == provider_key(p)):
            return True
    return False


# --------------------------------------------------------------------------------------
# API key file
# --------------------------------------------------------------------------------------

_ENV_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def read_api_key(path, var="OPENROUTER_API_KEY"):
    """The API key from a key file, read at run time by the process that sends the requests.

    The file holds either just the key (one line), or KEY=VALUE lines (an env file; "export " and quotes
    around the value are allowed, lines starting with "#" are comments): then the value of the last
    uncommented `var` line is used. "~" is expanded. Errors raise FatalRequestError naming the file and line
    numbers only; the key itself is never printed or put in a message.
    """
    p = Path(os.path.expanduser(str(path)))
    if not p.is_file():
        raise FatalRequestError(f"API key file {p} does not exist (set --judge_api_key_file)")
    try:
        mode = p.stat().st_mode & 0o777
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as err:  # a binary or wrongly encoded file is a setup error too (exit 78)
        raise FatalRequestError(f"API key file {p} cannot be read ({type(err).__name__})") from None
    if mode & 0o077:
        print(f"WARNING: API key file {p} can be read by other users (mode {mode:o}); "
              f"`chmod 600 {p}` keeps it private", flush=True)
    lines = [(i + 1, line.strip()) for i, line in enumerate(text.splitlines())]
    lines = [(n, line) for n, line in lines if line and not line.startswith("#")]
    if any(_ENV_LINE.match(line) for _, line in lines):
        value, where = None, None
        for n, line in lines:
            m = _ENV_LINE.match(line)
            if m and m.group(1) == var:
                value, where = m.group(2).strip(), n
        if value is None:
            raise FatalRequestError(f"API key file {p} has KEY=VALUE lines but no uncommented {var}= line")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if not value.strip():
            raise FatalRequestError(f"API key file {p}: the {var}= line (line {where}) is empty")
        return value.strip()
    if len(lines) != 1:
        raise FatalRequestError(f"API key file {p} must hold one line with the key, or KEY=VALUE lines with "
                                f"{var}= (found {len(lines)} non-empty lines)")
    return lines[0][1]


# --------------------------------------------------------------------------------------
# Usage meter: cost and provider of every answer the client really received
# --------------------------------------------------------------------------------------

def provider_key(name):
    """Comparable form of a provider name or endpoint slug: "DeepInfra" and "deepinfra/turbo" -> "deepinfra"."""
    if not name:
        return ""
    return re.sub(r"[^a-z0-9]", "", str(name).split("/")[0].lower())


class UsageMeter:
    """Money spent and providers seen, for the answers a ChatClient really received from its server.

    Answers served from an on-disk cache (CachedChatClient, R5) never reach the client, so they cost 0 here.
    GAP: owner request 2026-12-22 (cost total that survives resume). Our choice: a per-answer ledger file rather
    than a running total in the checkpoint, so money spent in a step that is cut off (and redone) is still counted.
    ledger_path   optional jsonl file: one line {"t", "cost", "provider", "model"} per answer that reported a
                  cost or a provider (no prompt text, no key). It is read at start, so the totals survive a
                  restart, and each paid answer is counted exactly once: a step that is cut off and redone
                  finds its answers in the cache and adds nothing. A line cut short by a crash is skipped.
    expected_provider   the pinned provider slug (e.g. "deepinfra/turbo"). An answer from another provider is
                  counted in n_unexpected and warned about (it should never happen with fallbacks off).
    Thread-safe.
    """

    def __init__(self, ledger_path=None, expected_provider=None, name="judge"):
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.expected_provider = expected_provider
        self.name = name
        self._lock = threading.Lock()
        self.cost_usd = 0.0
        self.n_answers = 0
        self.n_cost_missing = 0
        self.n_unexpected = 0
        self.providers = {}
        if self.ledger_path is not None and self.ledger_path.exists():
            raw = self.ledger_path.read_bytes()
            for line in raw.decode("utf-8", errors="replace").splitlines():
                try:
                    row = json.loads(line)
                    self._add(row.get("cost"), row.get("provider"))
                except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
                    continue  # a line cut short by a crash
            if raw and not raw.endswith(b"\n"):
                with open(self.ledger_path, "ab") as f:
                    f.write(b"\n")

    def _add(self, cost, provider):
        self.n_answers += 1
        if cost is None:
            self.n_cost_missing += 1
        else:
            self.cost_usd += float(cost)
        label = str(provider) if provider else "unknown"
        self.providers[label] = self.providers.get(label, 0) + 1
        unexpected = bool(self.expected_provider and provider
                          and provider_key(provider) != provider_key(self.expected_provider))
        if unexpected:
            self.n_unexpected += 1
        return unexpected

    def record(self, cost, provider, model=None):
        """Count one answer. Returns True if it came from a provider other than the pinned one."""
        if cost is None and not provider:
            return False  # a local server (mlx_lm, vLLM): nothing to count
        try:
            cost = None if cost is None else float(cost)
        except (TypeError, ValueError):
            cost = None
        with self._lock:
            unexpected = self._add(cost, provider)
            if self.ledger_path is not None:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.ledger_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": round(time.time(), 3), "cost": cost, "provider": provider,
                                        "model": model}) + "\n")
                    f.flush()
            n_unexpected = self.n_unexpected
        if unexpected:
            _log(f"WARNING {self.name}: an answer came from provider '{provider}', not the pinned "
                 f"'{self.expected_provider}' ({n_unexpected} so far); check the provider pin")
        return unexpected

    def snapshot(self):
        with self._lock:
            return {"cost_usd": self.cost_usd, "n_answers": self.n_answers, "n_cost_missing": self.n_cost_missing,
                    "n_unexpected": self.n_unexpected, "providers": dict(self.providers)}

    @staticmethod
    def delta(new, old):
        """new - old for two snapshots (old None counts as empty)."""
        old = old or {"cost_usd": 0.0, "n_answers": 0, "n_cost_missing": 0, "n_unexpected": 0, "providers": {}}
        providers = {k: v - old["providers"].get(k, 0) for k, v in new["providers"].items()}
        return {"cost_usd": new["cost_usd"] - old["cost_usd"], "n_answers": new["n_answers"] - old["n_answers"],
                "n_cost_missing": new["n_cost_missing"] - old["n_cost_missing"],
                "n_unexpected": new["n_unexpected"] - old["n_unexpected"],
                "providers": {k: v for k, v in providers.items() if v}}


@dataclass
class Completion:
    """One generated choice."""

    text: str  # the answer, with any thinking removed (cp.templates.strip_thinking)
    reasoning: str  # thinking text if the server returned it separately, else ""
    finish_reason: str  # "stop", "length", ... ("length" means max_tokens was hit)
    raw_content: str  # message.content exactly as the server returned it


class ChatClient:
    """Chat completions from an OpenAI-compatible server, with parallel requests and retries.

    base_url     e.g. "http://127.0.0.1:8080/v1" (mlx_lm.server default port) or
                 "http://host:8000/v1" (vLLM default port).
    model        name sent in each request. "default_model" is right for mlx_lm.server (see the
                 module notes); for vLLM use the served model name.
    temperature, top_p, max_tokens   default sampling settings; each call can override them.
                 Paper: training temperature 1.0, top-p 0.9; evaluation temperature 1.0,
                 top-p 1.0, max 4096 tokens.
    top_k        None sends nothing. NOTE for vLLM: it applies the model's generation_config.json
                 as defaults (Qwen3 ships top_k=20), so pass top_k=-1 (or start vLLM with
                 --generation-config vllm) to sample with temperature and top-p only, as the
                 paper describes. mlx_lm.server already defaults to top_k=0 (off).
    thinking     True / False sends chat_template_kwargs={"enable_thinking": ...} (Qwen3);
                 None sends nothing (for models without a thinking switch).
    concurrency  how many requests are in flight at once (match the server's batch size).
    min_p        None sends nothing; a number sends "min_p" (0.0 = off; mlx_lm.server and vLLM read it).
    max_retries  retries per request for transient errors (connection errors, timeouts, HTTP 408/425/429/5xx),
                 with exponential backoff. None = retry for as long as it takes (owner rule R3, used for the
                 grader: an outage must never become a score).
    max_backoff  cap on one wait between retries, in seconds (R3: 600 = 10 minutes for the grader).
    retry_empty  True: an answer with no text at all is treated as an outage and retried (R3, grader).
    name         label used in the retry log lines.
    timeout      seconds per request (long generations on a laptop can take minutes).
    native_n     True: one request with n=k (vLLM). False: k requests with n=1 (works anywhere).
    extra_body   extra JSON fields sent with every request.
    api_key      "EMPTY" for local servers; for OpenRouter the key from read_api_key(). Kept only inside the SDK
                 client (and a private copy used to scrub it out of log lines and error messages).
    provider     None: no routing field. A provider slug or endpoint tag (OpenRouter, e.g. "deepinfra/turbo"):
                 every request carries {"provider": {"order": [provider], "allow_fallbacks": false},
                 "usage": {"include": true}}, so it is served by that endpoint only and reports its cost.
    usage        a UsageMeter that counts the cost and provider of every answer; None makes a fresh one
                 (no ledger) that checks answers against `provider`.
    openrouter   the server offers OpenRouter's free GET /key and GET /models/<id>/endpoints. None = True for an
                 openrouter.ai URL with a real key, False otherwise (local servers). It turns on the second look at
                 fatal-looking answers (_second_look) and key_usage(); it is also the default of preflight.
    preflight    free start-up checks in wait_until_ready (see _preflight): None = the value of openrouter.
    fatal_retries, max_rejected_in_a_row   the second look (see the notes at the top of this section).
    Every retry is logged to stderr and counted in self.n_retries. Errors follow classify_error: transient
    and credit errors are retried, policy blocks become a refusal answer, fatal ones raise FatalRequestError
    (after the second look, on OpenRouter).
    """

    def __init__(
        self,
        base_url="http://127.0.0.1:8080/v1",
        model="default_model",
        *,
        api_key="EMPTY",
        temperature=1.0,
        top_p=1.0,
        max_tokens=1024,
        top_k=None,
        min_p=None,
        thinking=None,
        concurrency=32,
        max_retries=5,
        max_backoff=30.0,
        retry_empty=False,
        name=None,
        timeout=900.0,
        native_n=False,
        extra_body=None,
        provider=None,
        usage=None,
        preflight=None,
        openrouter=None,
        fatal_retries=FATAL_RETRIES,
        max_rejected_in_a_row=MAX_REJECTED_IN_A_ROW,
    ):
        self.model = model
        self.base_url = base_url
        self.name = name or base_url
        self.defaults = {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "top_k": top_k,
            "min_p": min_p,
            "thinking": thinking,
        }
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.max_backoff = float(max_backoff)
        self.retry_empty = retry_empty
        self.n_retries = 0  # transient retries so far (all threads)
        self.n_credit_waits = 0  # of those, waits for credit (HTTP 402 and spending limits)
        self.n_policy_blocks = 0  # requests the provider blocked (turned into POLICY_REFUSAL_TEXT)
        self.n_fatal_retries = 0  # retries of fatal-looking answers (second look)
        self.n_rejected = 0  # requests turned into a "provider_rejected" answer (second look)
        self.fatal_retries = int(fatal_retries)
        self.max_rejected_in_a_row = int(max_rejected_in_a_row)
        self._n_ok = 0  # answers received (proof that the key, the model and the request form work)
        # Second look: fingerprints (a hash of the messages, never the text) of requests the provider kept rejecting.
        # _rejected_since_ok: distinct ones since the last answer (the "in a row" limit counts requests, not the
        # retries of one request); _known_rejected: all of them, so a retry of a rejected request is answered at once.
        self._rejected_since_ok = set()
        self._known_rejected = set()
        self._count_lock = threading.Lock()
        self._sleep = time.sleep  # tests replace this
        self._clock = time.monotonic  # tests replace this (credit notice throttle)
        self._last_credit_notice = {}  # credit reason -> clock time of its last notice
        self.native_n = native_n
        self.extra_body = dict(extra_body or {})
        self.provider = provider or None
        if self.provider:
            # Owner decision 2026-12-22: the grader is pinned to one provider endpoint with fallbacks off (mixing
            # providers gave broken JSON in calibration), and every answer reports its cost.
            self.extra_body.setdefault("provider", {"order": [self.provider], "allow_fallbacks": False})
            self.extra_body.setdefault("usage", {"include": True})
        self.usage = usage if usage is not None else UsageMeter(expected_provider=self.provider, name=self.name)
        self._secret = api_key if api_key and api_key != "EMPTY" and len(str(api_key)) >= 8 else None
        if openrouter is None:
            openrouter = bool(self._secret) and bool(_OPENROUTER_URL.match(str(base_url)))
        self.openrouter = bool(openrouter)
        if preflight is None:
            preflight = self.openrouter
        self.preflight = bool(preflight)
        self._preflight_done = False
        # The SDK's own retries are off: _create below retries, so the policy lives in one place.
        self._client = openai.OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0
        )

    def _scrub(self, text):
        """text with the API key (and any piece of it, see scrub_secret) replaced, for log lines and error messages.
        Always scrub the whole text first and cut it short afterwards."""
        return scrub_secret(text, self._secret)

    # ---- one request -------------------------------------------------------------------

    def _settings(self, overrides):
        unknown = set(overrides) - set(self.defaults)
        if unknown:
            raise TypeError(f"unknown sampling settings: {sorted(unknown)}")
        return {**self.defaults, **overrides}

    def _request_kwargs(self, messages, n, settings):
        body = dict(self.extra_body)
        if settings["top_k"] is not None:
            body["top_k"] = settings["top_k"]
        if settings["min_p"] is not None:
            body["min_p"] = settings["min_p"]
        if settings["thinking"] is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(settings["thinking"])}
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": settings["temperature"],
            "top_p": settings["top_p"],
            "max_tokens": settings["max_tokens"],
        }
        if n != 1:
            kwargs["n"] = n
        if body:
            kwargs["extra_body"] = body
        return kwargs

    @staticmethod
    def _to_completion(choice):
        message = choice.message
        content = message.content or ""
        finish = choice.finish_reason or ""
        if not content.strip():
            # A refusal reported in the OpenAI "refusal" field, or a content-filter stop with no text: a verdict
            # of the provider on this request, not an outage (an empty answer would be retried forever).
            # GAP: not in the paper (its judge never refused). Our choice: the refusal text becomes the answer, so
            # the callers' refusal rules apply (primer judge: R4 discard after the G10 retries; minors check: YES).
            refusal = getattr(message, "refusal", None)
            if refusal and str(refusal).strip():
                content = str(refusal)
            elif finish == "content_filter":
                content = POLICY_REFUSAL_TEXT
        # mlx_lm.server and new vLLM: "reasoning"; older vLLM: "reasoning_content".
        reasoning = getattr(message, "reasoning", None) or getattr(
            message, "reasoning_content", None
        )
        return Completion(
            text=strip_thinking(content),
            reasoning=reasoning or "",
            finish_reason=finish,
            raw_content=content,
        )

    def _backoff(self, attempt):
        """Seconds to wait before retry number attempt + 1: exponential with jitter, capped at max_backoff."""
        return min(self.max_backoff, 0.5 * 2.0 ** min(attempt, 30) * (0.5 + random.random()))

    def _parse(self, response, n):
        """n Completions from one response, or a ResponseBodyError / EmptyOutputError (both transient)."""
        usage = getattr(response, "usage", None)
        self.usage.record(getattr(usage, "cost", None) if usage is not None else None,
                          getattr(response, "provider", None), getattr(response, "model", None))
        body_error = getattr(response, "error", None)
        if body_error:
            info = body_error if isinstance(body_error, dict) else {"message": str(body_error)}
            meta = info.get("metadata") if isinstance(info.get("metadata"), dict) else {}
            raise ResponseBodyError(f"HTTP 200 with an error in the body: {info.get('code')} "
                                    f"{self._scrub(info.get('message'))[:200]}", code=info.get("code"),
                                    error_type=meta.get("error_type"), metadata=meta)
        choices = sorted(getattr(response, "choices", None) or [], key=lambda c: c.index)
        if not choices:
            raise ResponseBodyError("HTTP 200 with an empty choices list")
        for c in choices:
            err = getattr(c, "error", None)
            if err or c.finish_reason == "error":
                info = err if isinstance(err, dict) else {}
                meta = info.get("metadata") if isinstance(info.get("metadata"), dict) else {}
                raise ResponseBodyError(f"a choice ended with an error: {self._scrub(info.get('message'))[:200]}",
                                        code=info.get("code"), error_type=meta.get("error_type"), metadata=meta)
        if len(choices) != n:
            raise ValueError(
                f"server returned {len(choices)} choices for n={n}; it probably ignores 'n' "
                "(mlx_lm.server does). Use native_n=False."
            )
        completions = [self._to_completion(c) for c in choices]
        if self.retry_empty and all(
            not c.raw_content.strip() and not c.reasoning.strip() for c in completions
        ):
            raise EmptyOutputError("the server returned an empty answer")
        return completions

    def _fatal_message(self, err, note=""):
        status, error_type, message, _ = _error_details(err)
        hint = {
            401: "the API key was rejected: check the key file (--judge_api_key_file) or swap in a new key",
            403: "the key may not make this request (permission or guardrail)",
            404: "model or route not found: check the model id and the server URL",
        }.get(status, "unknown model id or malformed request: check the model id, the provider pin and the "
                      "request settings")
        kind = f", {error_type}" if error_type else ""
        note = f" {note}" if note else ""
        # Scrub the whole message first, then cut it (a cut made first could leave part of the key behind).
        return self._scrub(f"{self.name}: the server rejected the request (HTTP {status}{kind}): "
                           f"{self._scrub(message)[:300].rstrip(' .')}.{note} {hint}. Retrying cannot fix this, so "
                           "the run stops.")

    def _credit_notice(self, err):
        reason, advice = credit_reason(err)
        now = self._clock()
        with self._count_lock:
            self.n_credit_waits += 1
            last = self._last_credit_notice.get(reason)
            if last is not None and now - last < CREDIT_NOTICE_EVERY_S:
                return
            self._last_credit_notice[reason] = now
        _log(f"########## {self.name}: WAITING FOR CREDIT. {advice}. Nothing is scored meanwhile; requests are "
             "retried until this is fixed, then training goes on by itself. ##########")

    # ---- the second look at fatal-looking answers (see the notes at the top of this section) ----------------

    def _setup_check(self, status):
        """Ask OpenRouter's free GETs again whether the key (GET /key) and, for a 404, the model id (GET
        /models/<id>/endpoints) are fine. Returns "ok", "bad" (rejected: the setup really is broken) or "unknown"
        (the check itself failed for another reason, for example an outage)."""
        try:
            self._client.get("/key", cast_to=object)
            if status == 404 and ":" not in self.model:
                self._client.get(f"/models/{self.model}/endpoints", cast_to=object)
            return "ok"
        except Exception as err:  # noqa: BLE001
            return "bad" if classify_error(err) == "fatal" else "unknown"

    def _known_good_request_works(self, settings):
        """One tiny request with the same settings and provider pin (a few output tokens, billed like any answer):
        True if it is answered. Proves the request form and the endpoint work, so a rejection is about one input."""
        kwargs = self._request_kwargs([{"role": "user", "content": "Reply with the single word OK."}], 1,
                                      {**settings, "max_tokens": 8})
        try:
            self._parse(self._client.chat.completions.create(**kwargs), 1)
            with self._count_lock:
                self._n_ok += 1
            return True
        except Exception:  # noqa: BLE001
            return False

    def _second_look(self, err, tries, settings, fingerprint=None):
        """For a "fatal" error: ("retry", wait seconds) / ("reject", note) / ("fatal", note)."""
        if not self.openrouter:
            # GAP: owner rule R3 (wait out response-server outages). Seen live 2026-12-22: when a local mlx_lm.server
            # runs out of GPU memory its generation thread dies and it answers HTTP 404 to every chat request until
            # scripts/run_response_server.sh restarts it (about 3 minutes). A local server that answered at start-up
            # cannot have a wrong model id ("default_model"), so a 404 after that is an outage: wait for the
            # supervisor (capped backoff, no limit). Before the server was ever seen ready a 404 stays fatal.
            if getattr(self, "_ready_seen", False) and _status_of(err) == 404:
                wait = min(self.max_backoff, 2.0 * 2.0 ** min(tries, 8)) * (0.75 + 0.5 * random.random())
                return "retry", wait
            return "fatal", ""
        status = _status_of(err)
        provider_side = status == 400 and from_provider(err)
        setup_shown_to_work = self._n_ok > 0 or self._preflight_done
        if not provider_side and not (setup_shown_to_work and status in (401, 403, 404)):
            return "fatal", ""
        if status != 401 and fingerprint is not None and fingerprint in self._known_rejected:
            return self._reject(fingerprint)  # this very request was rejected before: no new waits
        if tries < self.fatal_retries:
            wait = min(self.max_backoff, FATAL_RETRY_BASE_S * 2.0 ** tries) * (0.75 + 0.5 * random.random())
            return "retry", wait
        check = self._setup_check(status)
        if check == "bad":
            what = "the model id" if status == 404 else "the key"
            return "fatal", f"After {tries} retries the free start-up check of {what} rejects it too."
        if status == 401 or check != "ok":
            return "fatal", f"It persisted over {tries} retries (the free key check says: {check})."
        if not (self._n_ok > 0 or self._known_good_request_works(settings)):
            return "fatal", f"It persisted over {tries} retries and a known-good request fails too."
        return self._reject(fingerprint)

    def _reject(self, fingerprint):
        with self._count_lock:
            new = fingerprint not in self._rejected_since_ok
            if new and len(self._rejected_since_ok) >= self.max_rejected_in_a_row:
                return "fatal", (f"{len(self._rejected_since_ok)} different requests in a row were rejected like "
                                 "this, with no answer in between, so the provider is rejecting everything.")
            self._rejected_since_ok.add(fingerprint)
            if fingerprint is not None:
                self._known_rejected.add(fingerprint)
            self.n_rejected += 1
        return "reject", ""

    def _create(self, messages, n, settings):
        """One HTTP request returning n Completions, retried on transient and credit errors."""
        kwargs = self._request_kwargs(messages, n, settings)
        attempt = 0
        fatal_tries = 0
        fingerprint = None
        while True:
            try:
                response = self._client.chat.completions.create(**kwargs)
                out = self._parse(response, n)
                with self._count_lock:
                    self._n_ok += 1
                    self._rejected_since_ok.clear()
                return out
            except Exception as err:  # noqa: BLE001 (sorted below)
                kind = classify_error(err)
                if kind == "policy":
                    with self._count_lock:
                        self.n_policy_blocks += 1
                    _log(f"{self.name}: the provider blocked a request "
                         f"({self._scrub(str(_error_details(err)[1] or 'content filter'))}); it counts as a refusal")
                    return [Completion(POLICY_REFUSAL_TEXT, "", "content_filter", POLICY_REFUSAL_TEXT)
                            for _ in range(n)]
                if kind == "fatal":
                    if isinstance(err, FatalRequestError):
                        raise
                    if fingerprint is None:
                        fingerprint = hashlib.sha256(json.dumps(messages, sort_keys=True, default=str)
                                                     .encode("utf-8")).hexdigest()[:16]
                    decision, detail = self._second_look(err, fatal_tries, settings, fingerprint)
                    status = _status_of(err)
                    if decision == "retry":
                        with self._count_lock:
                            self.n_fatal_retries += 1
                        _log(f"{self.name}: HTTP {status} ({self._scrub(_error_details(err)[2])[:200]}), but the setup "
                             f"has worked before; treated as a glitch: retry {fatal_tries + 1}/{self.fatal_retries} "
                             f"in {detail:.0f} s")
                        self._sleep(detail)
                        fatal_tries += 1
                        continue
                    if decision == "reject":
                        # GAP: see the notes at the top of this section. A failed answer, not a score: the callers'
                        # failure rules apply (G10 for the primer judge, YES for the minors check, G20h at eval).
                        _log(f"{self.name}: WARNING the provider keeps rejecting one request (HTTP {status}) while "
                             "the key, the model and other requests work; it is recorded as a failed answer "
                             f"({self.n_rejected} so far)")
                        return [Completion("", "", REJECTED_FINISH, "") for _ in range(n)]
                    raise FatalRequestError(self._fatal_message(err, detail)) from None
                if kind is None:
                    if isinstance(err, openai.APIStatusError):
                        # An HTTP error with a status no class covers: a crash (the wrapper restarts the run), with
                        # the key scrubbed out and the SDK error (with its request) not chained.
                        raise RuntimeError(self._scrub(f"{self.name}: unexpected HTTP {_status_of(err)}: "
                                                       f"{self._scrub(_error_details(err)[2])[:300]}")) from None
                    raise
                if kind == "credit":
                    self._credit_notice(err)
                if self.max_retries is not None and attempt >= self.max_retries:
                    raise RuntimeError(
                        f"request failed after {self.max_retries + 1} attempts: {self._scrub(err)}"
                    ) from None
                # Exponential backoff with jitter, so parallel requests do not retry in lockstep.
                wait = self._backoff(attempt)
                with self._count_lock:
                    self.n_retries += 1
                _log(f"{self.name}: transient error ({type(err).__name__}: {self._scrub(err)[:200]}); "
                     f"retry {attempt + 1} in {wait:.1f} s")
                self._sleep(wait)
                attempt += 1

    # ---- public API --------------------------------------------------------------------

    def chat(self, messages, n=1, **settings):
        """n completions for one conversation. Returns a list of n Completions."""
        return self.chat_many([messages], n=n, **settings)[0]

    def chat_many(self, conversations, n=1, **settings):
        """n completions for each conversation, requests sent in parallel.

        conversations: list of message lists ([{"role": "user", "content": ...}, ...]).
        settings: overrides for temperature, top_p, max_tokens, top_k, thinking.
        Returns a list (same order as conversations) of lists of n Completions.
        If any request still fails after its retries, the error is raised and the requests
        that have not started are cancelled.
        """
        settings = self._settings(settings)
        if self.native_n:
            jobs = [(i, n) for i in range(len(conversations))]
        else:
            jobs = [(i, 1) for i in range(len(conversations)) for _ in range(n)]

        results = [[] for _ in conversations]
        pool = ThreadPoolExecutor(max_workers=max(1, self.concurrency))
        try:
            futures = [
                pool.submit(self._create, conversations[i], k, settings) for i, k in jobs
            ]
            # Collect in submission order, so each conversation's completions stay in order.
            for (i, _), future in zip(jobs, futures):
                results[i].extend(future.result())
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        return results

    def texts(self, conversations, n=1, **settings):
        """Like chat_many, but returns only the answer strings: list of lists of n strings."""
        return [[c.text for c in group] for group in self.chat_many(conversations, n=n, **settings)]

    def wait_until_ready(self, timeout=600.0, interval=2.0, log_every=60.0):
        """Block until the server answers GET /v1/models (both mlx_lm.server and vLLM have it).

        timeout None waits for as long as it takes (R3, for the grader), logging every log_every seconds.
        """
        start = time.time()
        last_log = start
        while True:
            try:
                self._client.models.list()
                if self.preflight and not self._preflight_done:
                    self._preflight()
                self._ready_seen = True
                return
            except Exception as err:  # noqa: BLE001
                if classify_error(err) == "fatal" and not isinstance(err, FatalRequestError):
                    raise FatalRequestError(self._fatal_message(err)) from None
                if not is_transient(err):
                    raise
                if timeout is not None and time.time() - start > timeout:
                    raise TimeoutError(f"server not ready after {timeout} s: {self._scrub(err)}") from None
                if time.time() - last_log >= log_every:
                    _log(f"{self.name}: still waiting for the server ({time.time() - start:.0f} s): "
                         f"{self._scrub(err)}")
                    last_log = time.time()
                self._sleep(interval)

    def _preflight(self):
        """Free start-up checks for OpenRouter (GET requests only, nothing is billed), run once by wait_until_ready.

        Measured live 2026-12-22: OpenRouter's GET /models is public, so it answers 200 even for a wrong key or an
        unknown model id; without these checks a rejected key is only found at the first paid request, after the
        policy, the KL reference and the embedder are loaded.
          1. GET /key: HTTP 401 means the key is rejected: FatalRequestError (exit 78), before any model is loaded.
          2. GET /models/<model>/endpoints: HTTP 404 means the model id is unknown: FatalRequestError.
          3. The provider pin is compared with the listed endpoints (pin_matches_endpoints). No match is only a loud
             warning, not an error: the endpoint may be down for now (owner rule R3: wait), but it may also be a
             typo in the pin, and then every request waits with "No endpoints found".
        Any other error of these requests follows classify_error, like a chat request (an outage here waits, R3).
        # GAP: not in the paper (owner rule R3 and the exit-78 rule). Our choice: check at start with free GETs,
        # rather than with a paid one-token chat request, so a restart loop costs nothing.
        """
        self._client.get("/key", cast_to=object)
        if ":" not in self.model:  # a routing variant such as ":nitro" has no listing of its own
            try:
                listing = self._client.get(f"/models/{self.model}/endpoints", cast_to=object)
            except openai.NotFoundError:
                raise FatalRequestError(self._scrub(
                    f"{self.name}: the model id {self.model!r} is not known to {self.base_url} (GET "
                    f"/models/{self.model}/endpoints gave HTTP 404): check the model id. Retrying cannot fix "
                    "this, so the run stops.")) from None
            data = listing.get("data") if isinstance(listing, dict) else None
            endpoints = data.get("endpoints") if isinstance(data, dict) else None
            if self.provider and isinstance(endpoints, list):
                if pin_matches_endpoints(self.provider, endpoints):
                    tags = [e.get("tag") for e in endpoints if isinstance(e, dict)
                            and pin_matches_endpoints(self.provider, [e])]
                    _log(f"{self.name}: provider pin '{self.provider}' selects endpoint(s) {tags} of {self.model}")
                else:
                    tags = sorted(str(e.get("tag")) for e in endpoints if isinstance(e, dict))
                    _log(f"########## WARNING {self.name}: the provider pin '{self.provider}' matches none of the "
                         f"endpoints OpenRouter lists for {self.model} now ({tags}). Requests will wait (owner rule "
                         "R3) until such an endpoint is served. If the pin has a typo, stop and fix it. ##########")
        self._preflight_done = True

    def key_usage(self):
        """The key's total billed spend in USD (OpenRouter's free GET /key, field "usage", all time), or None for a
        server that is not OpenRouter or when the request fails. Never raises and never retries: it is only used to
        compare the cost ledger with what was really billed (cp.cp_reward logs the gap now and then)."""
        if not self.openrouter:
            return None
        try:
            body = self._client.get("/key", cast_to=object)
            data = body.get("data") if isinstance(body, dict) else None
            usage = data.get("usage") if isinstance(data, dict) else None
            return None if usage is None else float(usage)
        except Exception:  # noqa: BLE001 (a diagnostic only)
            return None

    def close(self):
        self._client.close()


# --------------------------------------------------------------------------------------
# On-disk answer caches (owner rule R5)
# --------------------------------------------------------------------------------------

def cache_key(*parts):
    """sha256 hex digest of the JSON form of parts (stable across runs and machines)."""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    """A key -> JSON value store kept in one append-only jsonl file ({"key": ..., "value": ..., ...}).

    Loaded fully into memory at start. A line cut short by a crash is skipped on load (and a newline is
    added first, so the next line starts cleanly). Lines are flushed as they are written; a line lost in a
    power cut only means that one call is made again. Thread-safe.
    durable  True: every line is also forced to the disk (F_FULLFSYNC on macOS) before put() returns, for records
             that other durable files depend on (the minors verdicts, next to the F_FULLFSYNC discard list).
    """

    def __init__(self, path, durable=False):
        self.path = Path(path)
        self.durable = bool(durable)
        self.data = {}
        self.n_bad_lines = 0
        self._lock = threading.Lock()
        if self.path.exists():
            with open(self.path, "rb") as f:
                raw = f.read()
            for line in raw.decode("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    self.data[row["key"]] = row["value"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    self.n_bad_lines += 1
            if raw and not raw.endswith(b"\n"):
                with open(self.path, "ab") as f:
                    f.write(b"\n")
        self.hits = 0
        self.misses = 0

    def __len__(self):
        return len(self.data)

    def __contains__(self, key):
        return key in self.data

    def get(self, key):
        with self._lock:
            if key in self.data:
                self.hits += 1
                return self.data[key]
            self.misses += 1
            return None

    def put(self, key, value, **meta):
        with self._lock:
            self.data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, **meta, "value": value}, ensure_ascii=False) + "\n")
                f.flush()
                if self.durable:
                    from cp.discard import full_fsync

                    full_fsync(f.fileno())


class CachedChatClient:
    """ChatClient wrapper that stores every answer on disk, so a step replayed after a restart does not call
    the server again for identical inputs (owner rule R5; used for the primer grader).

    Key: sha256 of (model label, the full conversation, n, every sampling setting, cache_salt).
    # GAP: R5 says "model name + full judge prompt". We also put the sampling settings and a salt (the G10
    # retry number) in the key; otherwise a retry at temperature 0.7 would get back the cached greedy answer
    # it is meant to replace.
    Only real answers are cached: transient errors are retried inside the client and never stored.
    Other attributes (wait_until_ready, n_retries, ...) pass through to the wrapped client.
    """

    supports_cache_salt = True  # CreativePrimingReward passes cache_salt only to clients that take it

    def __init__(self, client, path, model_label=None):
        self.client = client
        self.cache = DiskCache(path)
        self.model_label = model_label or client.model

    def __getattr__(self, name):
        return getattr(self.client, name)

    def chat_many(self, conversations, n=1, cache_salt=None, **settings):
        full = self.client._settings(settings) if hasattr(self.client, "_settings") else dict(settings)
        keys = [cache_key("chat", self.model_label, conv, n, full, cache_salt) for conv in conversations]
        results = [None] * len(conversations)
        todo = []
        for i, k in enumerate(keys):
            hit = self.cache.get(k)
            if hit is not None:
                results[i] = [Completion(**c) for c in hit]
            else:
                todo.append(i)
        if todo:
            fresh = self.client.chat_many([conversations[i] for i in todo], n=n, **settings)
            for i, comps in zip(todo, fresh):
                results[i] = comps
                self.cache.put(keys[i], [asdict(c) for c in comps], model=self.model_label, salt=cache_salt)
        return results

    def chat(self, messages, n=1, cache_salt=None, **settings):
        return self.chat_many([messages], n=n, cache_salt=cache_salt, **settings)[0]

    def texts(self, conversations, n=1, cache_salt=None, **settings):
        return [[c.text for c in g] for g in self.chat_many(conversations, n=n, cache_salt=cache_salt, **settings)]


class CachedScorer:
    """Reward-model wrapper that stores every score on disk, keyed by sha256(model name, prompt, response)
    (owner rule R5, "same for reward-model scores"). Only the pairs not in the cache are scored, so a
    fully cached call does not even load the model when the inner scorer loads lazily (UnloadingScorer)."""

    def __init__(self, scorer, path, model_name):
        self.scorer = scorer
        self.cache = DiskCache(path)
        self.model_name = model_name

    def score(self, prompts, responses):
        if len(prompts) != len(responses):
            raise ValueError("prompts and responses must have the same length")
        keys = [cache_key("rm", self.model_name, p, r) for p, r in zip(prompts, responses)]
        out = [self.cache.get(k) for k in keys]
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            fresh = self.scorer.score([prompts[i] for i in todo], [responses[i] for i in todo])
            for i, v in zip(todo, fresh):
                out[i] = float(v)
                self.cache.put(keys[i], float(v))
        return out


# --------------------------------------------------------------------------------------
# Shared helper
# --------------------------------------------------------------------------------------

def default_device():
    """'cuda' if available, else 'mps' (Apple GPU), else 'cpu'."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------------------
# 2. Reward model (Skywork-Reward-V2)
# --------------------------------------------------------------------------------------

SKYWORK_RM = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"


def format_rm_conversation(tokenizer, prompt, response):
    """Reward-model input text for one (prompt, response) pair, exactly as the Skywork model card
    does it: a [user, assistant] conversation through the tokenizer's chat template (no system
    prompt, the card says not to add one), then the leading BOS is removed because the tokenizer
    adds BOS again when the text is tokenized.

    The prompt must be the ORIGINAL prompt, without the primer (paper Eq. ck: q_k is scored
    against X^j).
    """
    conversation = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    text = tokenizer.apply_chat_template(conversation, tokenize=False)
    if tokenizer.bos_token is not None and text.startswith(tokenizer.bos_token):
        text = text[len(tokenizer.bos_token):]
    return text


class RewardModelScorer:
    """Raw scalar reward r_RM(X, Y) from a sequence-classification reward model, batched.

    model_name   default Skywork/Skywork-Reward-V2-Llama-3.1-8B (the paper's quality RM; the
                 gate T = -5.0 is on this model's raw score scale).
    device       None picks cuda, then mps, then cpu.
    dtype        "bfloat16" as in the model card.
    batch_size   pairs per forward pass. Pairs are sorted by length first to limit padding.
    max_length   tokens; the card says the model was trained up to 16,384 tokens.
    attn_implementation   None -> "sdpa" (the card uses flash_attention_2, which needs CUDA).

    Batching uses RIGHT padding with the model's pad token (<|finetune_right_pad_id|>, id 128004
    for Skywork). The classification head reads the last non-pad token, so a padded batch gives
    the same scores as one pair at a time; check_batching() measures this on the loaded model.
    """

    def __init__(
        self,
        model_name=SKYWORK_RM,
        device=None,
        dtype="bfloat16",
        batch_size=8,
        max_length=16384,
        attn_implementation=None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or default_device()
        self.batch_size = batch_size
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            dtype=getattr(torch, dtype),
            device_map=self.device,
            attn_implementation=attn_implementation or "sdpa",
            num_labels=1,
        )
        self.model.eval()

        # The head finds the last real token through config.pad_token_id, so the tokenizer must
        # pad with that same id, or scores would be read at the wrong position.
        tok_pad = self.tokenizer.pad_token_id
        cfg_pad = self.model.config.pad_token_id
        if tok_pad is None and cfg_pad is None:
            raise ValueError(f"{model_name}: neither tokenizer nor config defines a pad token")
        if tok_pad is None:
            self.tokenizer.pad_token = self.tokenizer.convert_ids_to_tokens(cfg_pad)
        elif cfg_pad is None:
            self.model.config.pad_token_id = tok_pad
        elif tok_pad != cfg_pad:
            raise ValueError(f"{model_name}: tokenizer pad id {tok_pad} != config pad id {cfg_pad}")
        self.n_truncated = 0  # how many pairs were cut to max_length so far

    def score(self, prompts, responses):
        """Raw RM scores (list of floats), one per (prompt, response) pair."""
        if len(prompts) != len(responses):
            raise ValueError("prompts and responses must have the same length")
        if len(prompts) == 0:
            return []
        texts = [format_rm_conversation(self.tokenizer, p, r) for p, r in zip(prompts, responses)]
        # add_special_tokens=True adds the single BOS the card relies on.
        encoded = self.tokenizer(texts, add_special_tokens=True)["input_ids"]
        for i, ids in enumerate(encoded):
            if len(ids) > self.max_length:
                encoded[i] = ids[: self.max_length]
                self.n_truncated += 1

        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]), reverse=True)
        scores = [0.0] * len(encoded)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer.pad(
                {"input_ids": [encoded[i] for i in idx]}, padding=True, return_tensors="pt"
            )
            batch = {k: v.to(self.model.device) for k, v in batch.items()}
            with self.torch.no_grad():
                logits = self.model(**batch).logits[:, 0].float().cpu().tolist()
            for i, s in zip(idx, logits):
                scores[i] = s
        return scores

    def score_one(self, prompt, response):
        return self.score([prompt], [response])[0]

    def check_batching(self, prompts, responses):
        """Largest absolute gap between batched scores and one-at-a-time scores (should be ~0;
        bf16 kernels can differ slightly between batch shapes)."""
        batched = self.score(prompts, responses)
        single = [self.score_one(p, r) for p, r in zip(prompts, responses)]
        return max(abs(a - b) for a, b in zip(batched, single))


# --------------------------------------------------------------------------------------
# 3. Embedders
# --------------------------------------------------------------------------------------

QWEN3_EMBED = "Qwen/Qwen3-Embedding-0.6B"  # training rewards (phi)
JINA_V5_SMALL = "jinaai/jina-embeddings-v5-text-small"  # evaluation metrics

# Per-model settings, from each model card:
#  - Qwen3-Embedding-0.6B: plain sentence-transformers model, no remote code. Its "query" prompt
#    is an instruction for search queries; documents get no prompt.
#    # GAP: the paper does not say whether a prompt was used. Responses and primers are compared
#    # with each other (symmetric), so we use no prompt, as for documents.
#  - jina-embeddings-v5-text-small: needs trust_remote_code=True (custom code, also needs
#    peft>=0.15.2, installed), takes a task= argument in encode(): one of "retrieval" (with
#    prompt_name "query"/"document"), "text-matching", "clustering", "classification".
#    1024 dims (Matryoshka), last-token pooling, 32K context, licence CC BY-NC 4.0.
#    The task picks a LoRA adapter and is required (its custom_st.py raises without one). Its
#    sentence-transformers config sets default_prompt_name="document", so every text gets the
#    "Document: " prefix, the same prefix its transformers encode() uses by default.
#    # GAP: the paper does not name the task. We use "text-matching" (symmetric similarity).
EMBEDDER_PRESETS = {
    QWEN3_EMBED: {"trust_remote_code": False, "encode_kwargs": {}},
    JINA_V5_SMALL: {"trust_remote_code": True, "encode_kwargs": {"task": "text-matching"}},
}


def embedder_settings(model_name):
    """trust_remote_code and extra encode() arguments for a model (defaults for unknown models)."""
    preset = EMBEDDER_PRESETS.get(model_name, {"trust_remote_code": False, "encode_kwargs": {}})
    return {
        "trust_remote_code": preset["trust_remote_code"],
        "encode_kwargs": dict(preset["encode_kwargs"]),
    }


class Embedder:
    """Unit-length text embeddings (numpy float32, shape [n, D]) from sentence-transformers.

    Cosine similarity is then a dot product, and the paper's distance is
    d(a, b) = min(1, 1 - a . b) (cp.rewards.cos_dist / cp.metrics.cosine_distance).

    model_name     QWEN3_EMBED (training) or JINA_V5_SMALL (evaluation), or any ST model.
    device         None picks cuda, then mps, then cpu.
    batch_size     texts per forward pass.
    dtype          "float32" by default. With None, transformers 5 loads the checkpoint's own
                   dtype (bfloat16 for Qwen3-Embedding-0.6B, measured: distances move ~1e-3).
                   # GAP: the paper does not give the embedder precision; we use float32.
    max_seq_length None keeps the model's limit (32K for both); lower it to save memory.
    trust_remote_code, encode_kwargs   None uses EMBEDDER_PRESETS for the model.
    """

    def __init__(
        self,
        model_name=QWEN3_EMBED,
        device=None,
        batch_size=32,
        dtype="float32",
        max_seq_length=None,
        trust_remote_code=None,
        encode_kwargs=None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        settings = embedder_settings(model_name)
        if trust_remote_code is None:
            trust_remote_code = settings["trust_remote_code"]
        self.encode_kwargs = settings["encode_kwargs"] if encode_kwargs is None else dict(encode_kwargs)
        self.batch_size = batch_size
        self.device = device or default_device()
        model_kwargs = {"dtype": getattr(torch, dtype)} if dtype else None
        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            trust_remote_code=trust_remote_code,
            model_kwargs=model_kwargs,
        )
        if max_seq_length is not None:
            self.model.max_seq_length = max_seq_length
        self.dim = self.model.get_embedding_dimension()

    def encode(self, texts):
        """Embed a list of strings. Returns float32 [len(texts), D] with unit-length rows."""
        texts = list(texts)
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            **self.encode_kwargs,
        )
        emb = np.asarray(emb, dtype=np.float32)
        # Normalize again in float32 so every row has length 1 up to float32 rounding.
        return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
