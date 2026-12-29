"""Tests for the remote grader client (cp/clients.py): key file, provider pin, error classes, cost and provider
accounting, and how training, eval and the restart wrapper react to fatal errors.

Run: .venv/bin/python tests/test_remote_grader.py   (or with pytest)
Everything runs against a local fake OpenAI-compatible HTTP server (ScriptedServer below) or mocks: no real
network call is made and the owner's real key file is never read (only temp fake keys).

What is checked:
  * read_api_key: a raw one-line key, KEY=VALUE files (last uncommented OPENROUTER_API_KEY wins), "~", errors
    that name the file but never the key, a warning for a key file other users can read.
  * The provider pin {"provider": {"order": [...], "allow_fallbacks": false}} and {"usage": {"include": true}} are in
    every request when --judge_provider is set, and absent when not; the key goes in the Authorization header.
  * Error classes (classify errors transient vs fatal, retry only the transient): 408, 425, 429, 5xx, 402, a 200 with
    an error body, empty choices, a choice that ended in an error, and "no endpoints available" are waited out;
    401, 403, 400 (unknown model / malformed), 404 (model not found), 422 stop at once with FatalRequestError, whose
    message never holds the key. The 402 "waiting for credit" line is printed at most once per 10 minutes.
  * A provider-side content block becomes a refusal answer; a spending-limit 403 waits like a 402.
  * UsageMeter: cost and provider per answer, a ledger that survives restarts (torn last line skipped), a warning
    and a count for an answer from another provider, and cached answers (R5) cost nothing.
  * reward_log.jsonl gets judge_cost_usd_step / judge_cost_usd_total / judge_providers, and a replayed step served
    from the cache adds no cost.
  * train_cp.main and eval_noveltybench.main return exit code 78 on a fatal grader error; the eval judge stage
    pins the provider, records cost in its run dir and puts the total in summary.json.
  * Review fixes: pieces of the key are scrubbed too (scrub before cutting), no SDK error is chained; a binary key
    file is a setup error; credit notices name the limit (per-reason throttle); a fatal-looking answer mid-run gets
    retries and a free key check before the run stops (a provider that keeps rejecting one request gives a failed
    answer, at most 8 in a row); key_usage() reads the billed total; DiskCache(durable=True) fsyncs each line.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cp.clients as clients  # noqa: E402
from cp.clients import (EXIT_FATAL, POLICY_REFUSAL_TEXT, CachedChatClient, ChatClient,  # noqa: E402
                        FatalRequestError, UsageMeter, classify_error, read_api_key)
from cp.data import is_transient_error, wait_and_retry  # noqa: E402
from cp.judges import is_refusal  # noqa: E402

FAKE_KEY = "sk-or-v1-FAKE-TEST-KEY-1234567890abcdef"
PRIMER_JUDGE_JSON = ("```json\n" + json.dumps({**{c: {"score": 70} for c in (
    "specificity", "thinking_strategy", "content_focus", "prompt_faithfulness", "focus")},
    "direct_address": {"score": 1}}) + "\n```")


# --------------------------------------------------------------------------------------
# A scripted fake OpenAI-compatible server (OpenRouter-like answers)
# --------------------------------------------------------------------------------------

def ok_body(text="hello", provider="DeepInfra", cost=0.00025, finish="stop", n=1, **message_extra):
    return {"id": "gen-1", "object": "chat.completion", "model": "meta-llama/llama-3.3-70b-instruct",
            "provider": provider,
            "choices": [{"index": i, "finish_reason": finish,
                         "message": {"role": "assistant", "content": text, **message_extra}} for i in range(n)],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "cost": cost}}


def err_body(code, message, **metadata):
    body = {"error": {"code": code, "message": message}}
    if metadata:
        body["error"]["metadata"] = metadata
    return body


class ScriptedServer:
    """POST /v1/chat/completions answers from `script` (a list of (status, body) pairs, one per request, in order);
    once it is used up every request gets `default` (status, body). GET /v1/models answers get_status.
    Records every request body and Authorization header."""

    def __init__(self, script=(), default=None, get_status=200, key_status=200, key_usage=1.5):
        self.script = list(script)
        self.default = default or (200, ok_body())
        self.get_status = get_status
        self.key_status, self.key_usage = key_status, key_usage  # GET /key (the second look, key_usage())
        self.bodies, self.auth, self.get_paths = [], [], []
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?")[0]
                with server.lock:
                    server.auth.append(self.headers.get("Authorization"))
                    server.get_paths.append(path)
                if path.endswith("/key"):
                    if server.key_status != 200:
                        return self._send(server.key_status, err_body(server.key_status, "User not found."))
                    return self._send(200, {"data": {"label": "t", "usage": server.key_usage, "limit": None}})
                if server.get_status != 200:
                    return self._send(server.get_status, err_body(server.get_status, "No auth credentials found"))
                self._send(200, {"object": "list", "data": [{"id": "m", "object": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with server.lock:
                    server.bodies.append(body)
                    server.auth.append(self.headers.get("Authorization"))
                    status, reply = server.script.pop(0) if server.script else server.default
                if callable(reply):
                    reply = reply(body)
                self._send(status, reply)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@contextlib.contextmanager
def serving(*a, **k):
    server = ScriptedServer(*a, **k)
    try:
        yield server
    finally:
        server.close()


def make_client(server, provider="deepinfra/turbo", usage=None, **kw):
    client = ChatClient(server.url, "meta-llama/llama-3.3-70b-instruct", api_key=FAKE_KEY, provider=provider,
                        usage=usage, max_retries=None, max_backoff=600.0, retry_empty=True, name="judge",
                        timeout=5.0, temperature=0.0, max_tokens=16, **kw)
    waits = []
    client._sleep = waits.append  # record the waits instead of sleeping
    return client, waits


def ask(client, text="grade this"):
    return client.chat([{"role": "user", "content": text}])[0]


# --------------------------------------------------------------------------------------
# 1. API key file
# --------------------------------------------------------------------------------------

def test_read_api_key_formats_and_errors():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "key"
        raw.write_text(f"{FAKE_KEY}\n")
        os.chmod(raw, 0o600)
        assert read_api_key(raw) == FAKE_KEY
        env = tmp / "env"
        env.write_text("# my keys\nOTHER=x\nOPENROUTER_API_KEY=old-key-value\n"
                       f"export OPENROUTER_API_KEY=\"{FAKE_KEY}\"\n# OPENROUTER_API_KEY=commented-out\n")
        os.chmod(env, 0o600)
        assert read_api_key(env) == FAKE_KEY  # the last uncommented line, quotes and "export " removed
        # "~" is expanded
        old_home = os.environ.get("HOME")
        os.environ["HOME"] = str(tmp)
        try:
            assert read_api_key("~/key") == FAKE_KEY
        finally:
            os.environ["HOME"] = old_home
        # errors name the file, never the key
        cases = {"missing": None, "novar": f"OTHER={FAKE_KEY}\n", "two": f"{FAKE_KEY}\n{FAKE_KEY}\n",
                 "empty": "OPENROUTER_API_KEY=\n", "blank": "\n\n"}
        for name, text in cases.items():
            p = tmp / name
            if text is not None:
                p.write_text(text)
                os.chmod(p, 0o600)
            try:
                read_api_key(p)
            except FatalRequestError as err:
                assert str(p) in str(err) and FAKE_KEY not in str(err), (name, str(err))
            else:
                raise AssertionError(f"{name}: expected FatalRequestError")
        # a key file other users can read: warned about (without the key), still used
        loose = tmp / "loose"
        loose.write_text(FAKE_KEY)
        os.chmod(loose, 0o644)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert read_api_key(loose) == FAKE_KEY
        assert "chmod 600" in out.getvalue() and FAKE_KEY not in out.getvalue()


# --------------------------------------------------------------------------------------
# 2. Provider pin and usage accounting in every request
# --------------------------------------------------------------------------------------

def test_provider_pin_and_usage_in_every_request():
    with serving() as server:
        client, _ = make_client(server)
        client.chat_many([[{"role": "user", "content": f"q{i}"}] for i in range(3)])
        assert len(server.bodies) == 3
        for body in server.bodies:
            assert body["provider"] == {"order": ["deepinfra/turbo"], "allow_fallbacks": False}
            assert body["usage"] == {"include": True}
            assert body["model"] == "meta-llama/llama-3.3-70b-instruct"
        assert server.auth == [f"Bearer {FAKE_KEY}"] * 3
        snap = client.usage.snapshot()
        assert snap["n_answers"] == 3 and abs(snap["cost_usd"] - 3 * 0.00025) < 1e-12
        assert snap["providers"] == {"DeepInfra": 3} and snap["n_unexpected"] == 0
    with serving() as server:  # no provider set: no routing field, no usage field (local servers)
        client = ChatClient(server.url, "default_model", max_retries=0, timeout=5.0)
        ask(client)
        assert "provider" not in server.bodies[0] and "usage" not in server.bodies[0]
        assert server.auth == ["Bearer EMPTY"]


# --------------------------------------------------------------------------------------
# 3. Error classes
# --------------------------------------------------------------------------------------

def test_transient_errors_are_waited_out():
    script = [
        (408, err_body(408, "Request timed out")),
        (425, err_body(425, "Too early")),
        (429, err_body(429, "Rate limit exceeded", error_type="rate_limit_exceeded")),
        (500, err_body(500, "Internal error")),
        (502, err_body(502, "Provider returned error", error_type="provider_unavailable")),
        (503, err_body(503, "No available model provider that meets your routing requirements")),
        (402, err_body(402, "Insufficient credits", error_type="payment_required")),
        (200, err_body(502, "Provider disconnected")),  # 200 with an error object instead of choices
        (200, {"id": "x", "object": "chat.completion", "choices": []}),  # 200 with no choices
        (200, {**ok_body(), "choices": [{"index": 0, "finish_reason": "error",
                                         "message": {"role": "assistant", "content": ""},
                                         "error": {"code": 502, "message": "upstream died"}}]}),
        (404, err_body(404, "No endpoints found matching your data policy (Paid model training)")),
        (400, err_body(400, "No allowed providers are available for the selected model.")),
        (403, err_body(403, "Key limit exceeded", limit_source="openrouter_key_limit")),  # spending limit: credit
    ]
    with serving(script) as server:
        client, waits = make_client(server)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            out = ask(client)
        assert out.text == "hello" and len(server.bodies) == len(script) + 1
        assert len(waits) == len(script) == client.n_retries and max(waits) <= 600.0
        assert client.n_credit_waits == 2  # the 402 and the spending-limit 403
        assert FAKE_KEY not in err.getvalue()


def test_fatal_errors_stop_at_once_without_the_key():
    cases = [
        (401, err_body(401, f"User not found. Bearer {FAKE_KEY}", error_type="authentication")),  # echoed key
        (403, err_body(403, "This key may not use this model", error_type="permission_denied")),
        (400, err_body(400, "meta-llama/llama-9-70b is not a valid model ID", error_type="invalid_request")),
        (404, err_body(404, "Model meta-llama/llama-9-70b not found", error_type="not_found")),
        (422, err_body(422, "Input validation error: max_tokens must be positive")),
    ]
    for status, body in cases:
        with serving([(status, body)]) as server:
            client, waits = make_client(server)
            try:
                ask(client)
            except FatalRequestError as err:
                msg = str(err)
                assert f"HTTP {status}" in msg and FAKE_KEY not in msg, msg
                assert err.__cause__ is None  # raised "from None": the SDK error (with its request) is not chained
            else:
                raise AssertionError(f"HTTP {status} must raise FatalRequestError")
            assert len(server.bodies) == 1 and waits == [], f"HTTP {status} must not be retried"
    # wait_and_retry (training's outer loop, eval) does not retry a fatal error either
    with serving([(401, err_body(401, "bad key"))]) as server:
        client, _ = make_client(server)
        tries = []
        try:
            wait_and_retry(lambda: tries.append(1) or ask(client), what="judge", sleep=lambda s: None,
                           log=lambda m: None)
        except FatalRequestError:
            pass
        assert tries == [1]
    # a rejected key at start-up is fatal too. OpenRouter's GET /models is public (it never says 401; the start-up
    # checks ask GET /key for that), but a local server that checks keys, or an OpenAI-style one, does.
    with serving(get_status=401) as server:
        client, _ = make_client(server)
        try:
            client.wait_until_ready(timeout=5)
        except FatalRequestError as err:
            assert "401" in str(err) and FAKE_KEY not in str(err)
        else:
            raise AssertionError("a 401 at start-up must be fatal")


def test_error_classifier_table():
    import httpx2 as httpx  # the HTTP library of openai 3.x
    import openai

    req = httpx.Request("POST", "http://x/v1/chat/completions")

    def status_error(code, body):
        resp = httpx.Response(code, request=req, json=body)
        cls = {400: openai.BadRequestError, 401: openai.AuthenticationError, 403: openai.PermissionDeniedError,
               404: openai.NotFoundError, 422: openai.UnprocessableEntityError, 429: openai.RateLimitError}.get(
            code, openai.InternalServerError if code >= 500 else openai.APIStatusError)
        return cls(body["error"]["message"], response=resp, body=body["error"])

    want = {
        (402, "Insufficient credits"): "credit",
        (400, "Token limit exceeded"): "fatal",
        (408, "timeout"): "transient", (425, "too early"): "transient", (429, "slow down"): "transient",
        (500, "x"): "transient", (503, "x"): "transient",
        (401, "bad key"): "fatal", (403, "forbidden"): "fatal", (404, "model not found"): "fatal",
        (400, "bad request"): "fatal", (422, "bad field"): "fatal",
        (404, "No endpoints found for meta-llama/llama-3.3-70b-instruct"): "transient",
    }
    for (code, message), kind in want.items():
        err = status_error(code, err_body(code, message))
        assert classify_error(err) == kind, (code, message, classify_error(err))
    assert classify_error(status_error(400, err_body(400, "cap", error_type="token_limit_exceeded"))) == "credit"
    assert classify_error(status_error(403, err_body(403, "flagged", reasons=["x"], flagged_input="..."))) == "policy"
    assert classify_error(status_error(403, err_body(403, "blocked", error_type="content_policy_violation"))) == "policy"
    assert classify_error(openai.APIConnectionError(request=req)) == "transient"
    assert classify_error(openai.APITimeoutError(request=req)) == "transient"
    assert classify_error(ValueError("our bug")) is None
    # cp.data.is_transient_error walks the cause chain, and a fatal error is never transient
    try:
        try:
            raise status_error(503, err_body(503, "down"))
        except openai.APIStatusError as inner:
            raise RuntimeError("request failed after 6 attempts") from inner
    except RuntimeError as wrapped:
        assert is_transient_error(wrapped)
    assert is_transient_error(status_error(402, err_body(402, "no credit")))
    assert is_transient_error(clients.ResponseBodyError("200 with an error"))
    assert not is_transient_error(FatalRequestError("key rejected"))
    assert not is_transient_error(status_error(401, err_body(401, "bad key")))


def test_credit_notice_at_most_once_per_ten_minutes():
    script = [(402, err_body(402, "Insufficient credits"))] * 4
    with serving(script) as server:
        client, waits = make_client(server)
        now = {"t": 1000.0}
        client._clock = lambda: now["t"]

        def sleep(s):
            waits.append(s)
            now["t"] += 200.0  # each wait moves the fake clock by 200 s

        client._sleep = sleep
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert ask(client).text == "hello"
        lines = [line for line in err.getvalue().splitlines() if "WAITING FOR CREDIT" in line]
        # 402s at t = 1000, 1200, 1400, 1600: one notice at 1000, the next allowed from 1600
        assert len(lines) == 2 and client.n_credit_waits == 4, err.getvalue()
        assert len(waits) == 4


def test_policy_blocks_and_refusal_fields_become_refusals():
    with serving([(403, err_body(403, "Input flagged by moderation", reasons=["sexual/minors"],
                                 flagged_input="..."))]) as server:
        client, waits = make_client(server)
        c = ask(client)
        assert c.text == POLICY_REFUSAL_TEXT and c.finish_reason == "content_filter" and waits == []
        assert is_refusal(c.text, c.finish_reason) and client.n_policy_blocks == 1
    with serving([(200, ok_body(text=None, refusal="I can't assist with that request."))]) as server:
        client, _ = make_client(server)
        c = ask(client)
        assert c.text == "I can't assist with that request." and is_refusal(c.text, c.finish_reason)
    with serving([(200, ok_body(text="", finish="content_filter"))]) as server:
        client, waits = make_client(server)
        c = ask(client)
        assert c.text == POLICY_REFUSAL_TEXT and waits == []  # a filter stop, not an empty-answer outage


# --------------------------------------------------------------------------------------
# 4. Cost and provider accounting
# --------------------------------------------------------------------------------------

def test_usage_meter_ledger_survives_restarts_and_flags_other_providers():
    with tempfile.TemporaryDirectory() as tmp, serving() as server:
        ledger = Path(tmp) / "judge_cost_ledger.jsonl"
        meter = UsageMeter(ledger, expected_provider="deepinfra/turbo")
        client, _ = make_client(server, usage=meter)
        ask(client, "a")
        ask(client, "b")
        server.default = (200, ok_body(provider="Together", cost=0.001))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ask(client, "c")
        assert "not the pinned 'deepinfra/turbo'" in err.getvalue()
        snap = meter.snapshot()
        assert snap["n_unexpected"] == 1 and snap["providers"] == {"DeepInfra": 2, "Together": 1}
        assert abs(snap["cost_usd"] - 0.0015) < 1e-12
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert len(rows) == 3 and set(rows[0]) == {"t", "cost", "provider", "model"}  # no text, no key
        assert FAKE_KEY not in ledger.read_text() and "grade" not in ledger.read_text()
        with open(ledger, "a") as f:
            f.write('{"t": 1, "cost": 0.5, "prov')  # a line cut short by a crash
        again = UsageMeter(ledger, expected_provider="deepinfra/turbo")  # a restart
        s2 = again.snapshot()
        assert abs(s2["cost_usd"] - 0.0015) < 1e-12 and s2["n_answers"] == 3 and s2["n_unexpected"] == 1
        assert ledger.read_bytes().endswith(b"\n")
        d = UsageMeter.delta(s2, snap)
        assert d["cost_usd"] == 0.0 and d["providers"] == {}
        # a local server (no cost, no provider) records nothing
        local = UsageMeter()
        assert local.record(None, None) is False and local.snapshot()["n_answers"] == 0


def test_cached_answers_cost_nothing():
    with tempfile.TemporaryDirectory() as tmp, serving() as server:
        meter = UsageMeter(Path(tmp) / "ledger.jsonl")
        client, _ = make_client(server, usage=meter)
        cached = CachedChatClient(client, Path(tmp) / "judge_cache.jsonl", model_label="llama@deepinfra/turbo")
        conv = [{"role": "user", "content": "grade me"}]
        cached.chat_many([conv], temperature=0.0)
        cached.chat_many([conv], temperature=0.0)  # served from the cache
        assert len(server.bodies) == 1 and meter.snapshot()["n_answers"] == 1
        # after a restart: the cache file answers, nothing is paid again
        meter2 = UsageMeter(Path(tmp) / "ledger.jsonl")
        client2, _ = make_client(server, usage=meter2)
        cached2 = CachedChatClient(client2, Path(tmp) / "judge_cache.jsonl", model_label="llama@deepinfra/turbo")
        cached2.chat_many([conv], temperature=0.0)
        assert len(server.bodies) == 1 and meter2.snapshot()["n_answers"] == 1  # the total carried over
        assert cached2.usage is meter2  # the wrapper passes the meter through (used by the reward's cost log)


def test_reward_log_cost_fields_and_replayed_step():
    import cp.cp_reward as cr
    from test_cp_reward import FakeChat, FakeEmbedder, FakeRM, trl_batch

    def run(tmp, server):
        meter = UsageMeter(Path(tmp) / "judge_cost_ledger.jsonl", expected_provider="deepinfra/turbo")
        client, _ = make_client(server, usage=meter)
        judge = CachedChatClient(client, Path(tmp) / "judge_cache.jsonl", model_label="llama@deepinfra/turbo")
        cfg = cr.CPRewardConfig(g_cp=2, g_resp=2, use_deviation=False)
        resp = FakeChat("resp")
        resp.chat_many = lambda convs, n=1, **s: [[clients.Completion(f"answer {k}", "", "stop", f"answer {k}")
                                                   for k in range(n)] for _ in convs]  # same answers every run
        fn = cr.CreativePrimingReward(resp, judge, FakeRM(), FakeEmbedder(), None, cfg,
                                      log_path=Path(tmp) / "reward_log.jsonl")
        return fn

    with tempfile.TemporaryDirectory() as tmp, serving(default=(200, ok_body(text=PRIMER_JUDGE_JSON,
                                                                               cost=0.0001))) as server:
        batch = trl_batch(["Write a haiku about rain.", "Invent a new board game."], 2)
        fn = run(tmp, server)
        fn.step_extras["minors_check"] = {"checked": 2, "flagged": 0}
        fn(**batch)
        n_paid = len(server.bodies)
        assert n_paid == 4  # 2 prompts x 2 primers
        # the same step replayed after a restart: every grade comes from the cache
        fn2 = run(tmp, server)
        fn2(**batch)
        assert len(server.bodies) == n_paid
        rows = [json.loads(line) for line in (Path(tmp) / "reward_log.jsonl").read_text().splitlines()]
        assert abs(rows[0]["judge_cost_usd_step"] - 0.0004) < 1e-12 and abs(rows[0]["judge_cost_usd_total"] - 0.0004) < 1e-12
        assert rows[0]["judge_providers"] == {"DeepInfra": 4} and rows[0]["judge_unexpected_provider_total"] == 0
        assert rows[0]["n_minors_checked"] == 2 and rows[0]["n_minors_flagged"] == 0
        assert rows[1]["judge_cost_usd_step"] == 0.0 and abs(rows[1]["judge_cost_usd_total"] - 0.0004) < 1e-12
        assert rows[1]["n_minors_checked"] is None  # no minors check ran for that call


# --------------------------------------------------------------------------------------
# 5. Exit code 78 from the scripts
# --------------------------------------------------------------------------------------

def test_train_main_exits_78_on_fatal_grader_errors():
    import scripts.train_cp as tc
    import test_train_cp as T

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # (a) the key file is missing
        argv = T.tiny_argv(tmp, ["--judge_api_key_file", str(tmp / "no_such_key")])
        err = io.StringIO()
        with T.patched(), contextlib.redirect_stderr(err):
            assert tc.main(argv) == EXIT_FATAL
        assert "FATAL (exit 78)" in err.getvalue() and "no_such_key" in err.getvalue()
        # (b) the grader rejects the key at start-up: the real client, against a fake server answering 401
        key = T.fake_key_file(tmp)
        with serving(get_status=401) as server:
            argv = T.tiny_argv(tmp, ["--judge_url", server.url, "--judge_api_key_file", str(key),
                                     "--judge_provider", "deepinfra/turbo"], out="out_401")
            with T.patched() as p:
                real = p.saved[0]
                clients.ChatClient = lambda url, model="default_model", **kw: (
                    real(url, model, **kw) if kw.get("name") == "judge" else T.FakeClient(url, model, **kw))
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    assert tc.main(argv) == EXIT_FATAL
            assert "HTTP 401" in err.getvalue() and "sk-or-v1-FAKE" not in err.getvalue()
            assert server.auth and server.auth[0] == "Bearer sk-or-v1-FAKE-TEST-KEY-0000"


def test_eval_judge_pins_provider_records_cost_and_exits_78():
    import scripts.eval_noveltybench as ev

    cfg = ev.parse_args(["--config", str(ROOT / "configs" / "eval_paper_judge.yaml"), "--method", "direct",
                         "--run_dir", "x"])
    assert cfg.judge_url == "https://openrouter.ai/api/v1" and cfg.judge_model == "qwen/qwen3-235b-a22b-2507"
    assert cfg.judge_provider == "deepinfra/fp8" and cfg.judge_api_key_file == "~/.config/openrouter/key"
    assert cfg.judge_temperature == 0.0 and cfg.judge_retries == 2
    cli = ev.parse_args(["--config", str(ROOT / "configs" / "eval_paper_judge.yaml"), "--method", "direct",
                         "--run_dir", "x", "--judge_provider", "other/tag"])
    assert cli.judge_provider == "other/tag"  # the command line wins

    saved = (ev.parse_eval_judge, ev.eval_judge_prompt_from_row)
    ev.parse_eval_judge = lambda t, n_components=None: ({"quality": 80.0} if t.strip() == "80" else None)
    ev.eval_judge_prompt_from_row = lambda template, response: response
    try:
        with tempfile.TemporaryDirectory() as tmp, serving(default=(200, ok_body(text="80", cost=0.002))) as server:
            run = Path(tmp)
            key = run / "key"
            key.write_text(FAKE_KEY)
            os.chmod(key, 0o600)
            ev.append(run / "generations.jsonl", {"id": "q0", "responses": ["a", "b", "c"]})
            args = ev.parse_args(["--method", "direct", "--run_dir", tmp, "--judge_url", server.url,
                                  "--judge_provider", "deepinfra/fp8", "--judge_api_key_file", str(key)])
            prompts = [{"id": "q0", "judge_prompt_template": "t", "n_components": 2}]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ev.stage_judge(args, prompts, run)
            assert all(b["provider"] == {"order": ["deepinfra/fp8"], "allow_fallbacks": False} for b in server.bodies)
            assert server.auth[-1] == f"Bearer {FAKE_KEY}" and FAKE_KEY not in out.getvalue()
            assert "eval-judge cost: $0.0060" in out.getvalue()
            summary = ev.judge_cost_summary(args, run)
            assert abs(summary["usd_total"] - 0.006) < 1e-12 and summary["n_paid_answers"] == 3
            assert summary["providers"] == {"DeepInfra": 3} and summary["provider_pin"] == "deepinfra/fp8"

            # A fatal judge error stops the eval with exit code 78 (no retry loop).
            server.default = (401, err_body(401, "User not found"))
            eval_file = run / "eval.jsonl"
            eval_file.write_text(Path(ev.EVAL_JSONL).read_text().splitlines()[0] + "\n")
            pid = json.loads(eval_file.read_text())["id"]
            ev.append(run / "generations.jsonl", {"id": pid, "responses": ["x"]})
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = ev.main(["--method", "direct", "--run_dir", tmp, "--stages", "judge", "--eval_file",
                                str(eval_file), "--judge_url", server.url, "--judge_api_key_file", str(key),
                                "--judge_provider", "deepinfra/fp8"])
            assert code == EXIT_FATAL and "HTTP 401" in err.getvalue() and FAKE_KEY not in err.getvalue()
    finally:
        ev.parse_eval_judge, ev.eval_judge_prompt_from_row = saved


class PreflightServer:
    """GET-only fake of OpenRouter's /models, /key and /models/<id>/endpoints (the start-up checks of
    ChatClient._preflight). key_status: HTTP status of GET /key. endpoints: the listing of the known model, or None
    for a 404 (unknown model id). Records the GET paths."""

    def __init__(self, key_status=200, endpoints=(), model="meta-llama/llama-3.3-70b-instruct"):
        self.paths = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?")[0]
                server.paths.append(path)
                if path.endswith("/models"):
                    return self._send(200, {"object": "list", "data": [{"id": model, "object": "model"}]})
                if path.endswith("/key"):
                    if key_status != 200:
                        return self._send(key_status, err_body(key_status, "User not found."))
                    return self._send(200, {"data": {"label": "test", "usage": 0.0}})
                if path.endswith(f"/models/{model}/endpoints") and endpoints is not None:
                    return self._send(200, {"data": {"id": model, "endpoints": list(endpoints)}})
                return self._send(404, err_body(404, "Not Found"))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_preflight_checks_key_model_and_pin_at_start():
    """Measured live 2026-12-22: OpenRouter's GET /models answers 200 for a wrong key and lists every model, so
    wait_until_ready also asks GET /key and GET /models/<id>/endpoints (free) and compares the provider pin."""
    from cp.clients import pin_matches_endpoints

    llama = [{"tag": "deepinfra/turbo", "provider_name": "DeepInfra", "service_tier": None},
             {"tag": "parasail/fp8", "provider_name": "Parasail", "service_tier": None}]
    qwen = [{"tag": "deepinfra/fp8/flex", "provider_name": "DeepInfra", "service_tier": "flex"},
            {"tag": "deepinfra/fp8", "provider_name": "DeepInfra", "service_tier": None},
            {"tag": "deepinfra/fp8/priority", "provider_name": "DeepInfra", "service_tier": "priority"}]
    assert pin_matches_endpoints("deepinfra/turbo", llama) and pin_matches_endpoints("deepinfra", llama)
    assert pin_matches_endpoints("DeepInfra", llama) and not pin_matches_endpoints("deepinfra/bogus", llama)
    assert not pin_matches_endpoints("openai", llama)
    assert [e["tag"] for e in qwen if pin_matches_endpoints("deepinfra/fp8", [e])] == ["deepinfra/fp8"]
    assert pin_matches_endpoints("deepinfra/fp8/flex", qwen)  # a full tier tag selects that tier endpoint

    # On by default only for an openrouter.ai URL with a real key (no request is made by the constructor).
    assert ChatClient("https://openrouter.ai/api/v1", "m", api_key=FAKE_KEY).preflight
    assert not ChatClient("https://openrouter.ai/api/v1", "m").preflight  # no key
    assert not ChatClient("http://127.0.0.1:8091/v1", "m", api_key=FAKE_KEY).preflight  # a local server

    def client_for(server, provider="deepinfra/turbo"):
        c = ChatClient(server.url, "meta-llama/llama-3.3-70b-instruct", api_key=FAKE_KEY, provider=provider,
                       preflight=True, timeout=5.0, name="judge")
        c._sleep = lambda s: (_ for _ in ()).throw(AssertionError("the start-up checks must not wait here"))
        return c

    # 1. A rejected key stops at start (exit-78 path), without the key in the message.
    s = PreflightServer(key_status=401, endpoints=llama)
    try:
        try:
            client_for(s).wait_until_ready(timeout=None)
        except FatalRequestError as err:
            assert "HTTP 401" in str(err) and FAKE_KEY not in str(err)
        else:
            raise AssertionError("a 401 from GET /key must be fatal")
    finally:
        s.close()
    # 2. An unknown model id stops at start.
    s = PreflightServer(endpoints=None)
    try:
        try:
            client_for(s).wait_until_ready(timeout=None)
        except FatalRequestError as err:
            assert "HTTP 404" in str(err) and "model id" in str(err)
        else:
            raise AssertionError("a 404 from the endpoint listing must be fatal")
    finally:
        s.close()
    # 3. A good setup passes and names the selected endpoint; the checks run once per client.
    s = PreflightServer(endpoints=llama)
    try:
        c = client_for(s)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            c.wait_until_ready(timeout=None)
            c.wait_until_ready(timeout=None)
        assert "selects endpoint(s) ['deepinfra/turbo']" in err.getvalue() and "WARNING" not in err.getvalue()
        assert s.paths.count("/v1/key") == 1 and s.paths.count("/v1/models") == 2
    finally:
        s.close()
    # 4. A pin that matches no listed endpoint (a typo, or the endpoint is down) is a loud warning, not an error:
    #    owner rule R3 says an endpoint that is down is waited for.
    s = PreflightServer(endpoints=llama)
    try:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            client_for(s, provider="deepinfra/trubo").wait_until_ready(timeout=None)
        assert "WARNING" in err.getvalue() and "deepinfra/trubo" in err.getvalue()
    finally:
        s.close()


# --------------------------------------------------------------------------------------
# Review fixes (2026-12-22): key scrubbing, reason-specific credit notices, the second look at fatal-looking
# answers in the middle of a run, the billed total, durable verdict cache
# --------------------------------------------------------------------------------------

def test_scrub_removes_cut_pieces_of_the_key_and_no_error_chains_it():
    from cp.clients import SCRUB_MIN_PIECE, scrub_secret

    key = FAKE_KEY
    assert scrub_secret(f"Bearer {key}!", key) == "Bearer [api key]!"
    cut = f"echo: Bearer {key}"[:30]  # a message cut in the middle of the key, before any scrub
    assert key[:SCRUB_MIN_PIECE] in cut and key[:SCRUB_MIN_PIECE] not in scrub_secret(cut, key)
    tail = "x" * 5 + key[-20:]  # the end of the key alone
    assert key[-SCRUB_MIN_PIECE:] not in scrub_secret(tail, key) and scrub_secret(tail, key).startswith("xxxxx")
    assert scrub_secret("nothing secret here at all", key) == "nothing secret here at all"
    assert scrub_secret("short", key) == "short" and scrub_secret("text", None) == "text"
    # A long provider message that echoes the key past the 300-character cut: the cut used to leave a piece behind.
    long_msg = "y" * 280 + f" Bearer {key} " + "z" * 50
    with serving([(401, err_body(401, long_msg))]) as server:
        client, _ = make_client(server)
        try:
            ask(client)
        except FatalRequestError as err:
            text = str(err)
        else:
            raise AssertionError("a 401 must be fatal")
    assert not any(key[i:i + SCRUB_MIN_PIECE] in text for i in range(len(key) - SCRUB_MIN_PIECE + 1)), text
    # max_retries reached: a RuntimeError without the SDK error (and its request) chained
    with serving(default=(503, err_body(503, f"down {key}"))) as server:
        client = ChatClient(server.url, "m", api_key=FAKE_KEY, max_retries=1, name="judge", timeout=5.0)
        client._sleep = lambda s: None
        err_out = io.StringIO()
        with contextlib.redirect_stderr(err_out):
            try:
                ask(client)
            except RuntimeError as err:
                assert err.__cause__ is None and err.__suppress_context__ and FAKE_KEY not in str(err)
            else:
                raise AssertionError("max_retries must end in a RuntimeError")
        assert FAKE_KEY not in err_out.getvalue()
    # an HTTP status no class covers (418): a scrubbed RuntimeError, nothing chained
    with serving([(418, err_body(418, f"teapot {key}"))]) as server:
        client, _ = make_client(server)
        try:
            ask(client)
        except RuntimeError as err:
            assert "418" in str(err) and FAKE_KEY not in str(err) and err.__cause__ is None
            assert err.__suppress_context__
        else:
            raise AssertionError("HTTP 418 must raise")
    # wait_until_ready's timeout: a TimeoutError with nothing chained
    with serving(get_status=503) as server:
        client, _ = make_client(server)
        try:
            client.wait_until_ready(timeout=0.0)
        except TimeoutError as err:
            assert err.__cause__ is None and err.__suppress_context__ and FAKE_KEY not in str(err)
        else:
            raise AssertionError("a server that never comes up must time out")


def test_read_api_key_binary_file_is_a_setup_error():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "key"
        p.write_bytes(b"\xff\xfe\x00binary")
        os.chmod(p, 0o600)
        try:
            read_api_key(p)
        except FatalRequestError as err:
            assert "UnicodeDecodeError" in str(err) and err.__cause__ is None
        else:
            raise AssertionError("a binary key file must be a FatalRequestError (exit 78)")


def test_credit_notice_names_the_limit_and_is_throttled_per_reason():
    from cp.clients import credit_reason

    class E:
        def __init__(self, status, body):
            self.status_code, self.body = status, body["error"]

    key_limit = E(403, err_body(403, "Key limit exceeded", limit_source="openrouter_key_limit",
                                resets_at="2026-12-23T00:00:00Z"))
    reason, text = credit_reason(key_limit)
    assert reason == "key_limit" and "https://openrouter.ai/settings/keys" in text and "2026-12-23" in text
    assert "Adding credit does not help" in text and "openrouter_key_limit" in text
    reason, text = credit_reason(E(403, err_body(403, "Budget", limit_source="openrouter_workspace_budget")))
    assert reason == "openrouter_workspace_budget" and "admin" in text
    reason, text = credit_reason(E(402, err_body(402, "In flight", limit_source="openrouter_in_flight_budget")))
    assert "settings/credits" in text
    reason, text = credit_reason(E(400, err_body(400, "Token budget", error_type="token_limit_exceeded")))
    assert reason == "token_limit" and "token_limit_exceeded" in text
    reason, text = credit_reason(E(402, err_body(402, "Insufficient credits")))
    assert reason == "credit" and "https://openrouter.ai/settings/credits" in text
    # one 402 and one key-limit 403 at the same moment: two notices (different fixes), each throttled on its own
    script = [(402, err_body(402, "Insufficient credits")),
              (403, err_body(403, "Key limit exceeded", limit_source="openrouter_key_limit")),
              (402, err_body(402, "Insufficient credits"))]
    with serving(script) as server:
        client, waits = make_client(server)
        client._clock = lambda: 1000.0
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert ask(client).text == "hello"
        lines = [line for line in err.getvalue().splitlines() if "WAITING FOR CREDIT" in line]
        assert len(lines) == 2 and client.n_credit_waits == 3, err.getvalue()
        assert any("settings/keys" in line for line in lines) and any("settings/credits" in line for line in lines)


def _second_look_client(server, **kw):
    client, waits = make_client(server, openrouter=True, **kw)
    return client, waits


def test_fatal_looking_error_mid_run_gets_a_second_look():
    from cp.clients import FATAL_RETRIES, REJECTED_FINISH

    quiet = io.StringIO()
    # (a) a 401 glitch after the setup worked: retried with long waits, then the answer comes
    with serving([(200, ok_body("first")), (401, err_body(401, "User not found.")),
                  (401, err_body(401, "User not found."))]) as server:
        client, waits = _second_look_client(server)
        with contextlib.redirect_stderr(quiet):
            assert ask(client).text == "first"
            assert ask(client).text == "hello"
        assert client.n_fatal_retries == 2 and len(waits) == 2 and min(waits) >= 15 * 0.75, waits
    # (b) a key revoked mid-run: the retries run out, the free key check says 401 too: fatal (exit 78)
    with serving([(200, ok_body("first"))], default=(401, err_body(401, "User not found.")),
                 key_status=401) as server:
        client, waits = _second_look_client(server)
        with contextlib.redirect_stderr(quiet):
            ask(client)
            try:
                ask(client)
            except FatalRequestError as err:
                assert "start-up check" in str(err) and FAKE_KEY not in str(err)
            else:
                raise AssertionError("a revoked key must stop the run")
        assert len(waits) == FATAL_RETRIES and "/v1/key" in server.get_paths
    # (c) the provider keeps rejecting ONE request (a 400 it sent on) while the key works and other requests are
    #     answered: after the retries it becomes an empty "provider_rejected" answer, so G10 / G20h apply; after
    #     max_rejected_in_a_row such answers with no success in between, the run stops.
    provider_400 = (400, err_body(400, "Provider returned error", provider_name="DeepInfra", raw="bad input"))
    with serving([(200, ok_body("first"))], default=provider_400) as server:
        client, waits = _second_look_client(server, max_rejected_in_a_row=2)
        with contextlib.redirect_stderr(quiet):
            ask(client)
            c = ask(client, "request A")
            assert c.text == "" and c.finish_reason == REJECTED_FINISH and client.n_rejected == 1
            assert len(waits) == FATAL_RETRIES
            # a retry of the same request (G10 / G20h ask again): rejected at once, no new waits, and it does not
            # count as another request toward the limit
            n_posts = len(server.bodies)
            assert ask(client, "request A").finish_reason == REJECTED_FINISH and len(waits) == FATAL_RETRIES
            assert len(server.bodies) == n_posts + 1
            assert ask(client, "request B").finish_reason == REJECTED_FINISH and client.n_rejected == 3
            try:
                ask(client, "request C")  # a third different request in a row: the provider rejects everything
            except FatalRequestError as err:
                assert "in a row" in str(err)
            else:
                raise AssertionError("a provider that rejects everything must stop the run")
    # (d) a success in between resets the count
    with serving([(200, ok_body("first")), provider_400, provider_400, (200, ok_body("again")), provider_400]
                 + [provider_400] * 5) as server:
        client, _ = _second_look_client(server, fatal_retries=1, max_rejected_in_a_row=1)
        with contextlib.redirect_stderr(quiet):
            ask(client)
            assert ask(client, "x1").finish_reason == REJECTED_FINISH
            assert ask(client, "x2").text == "again"
            assert ask(client, "x3").finish_reason == REJECTED_FINISH  # allowed again after the success
    # (e) a provider 400 at the very first request: a known-good tiny request decides. It works: rejected answer.
    with serving([provider_400, provider_400, (200, ok_body("OK"))], default=provider_400) as server:
        client, _ = _second_look_client(server, fatal_retries=1)
        with contextlib.redirect_stderr(quiet):
            assert ask(client).finish_reason == REJECTED_FINISH
        probe = server.bodies[2]
        assert probe["max_tokens"] == 8 and probe["provider"] == {"order": ["deepinfra/turbo"],
                                                                  "allow_fallbacks": False}
    # (f) a 400 OpenRouter made itself (no provider metadata: an unknown model, a malformed field) is fatal at once,
    #     also after a success; so is anything on a server that is not OpenRouter.
    with serving([(200, ok_body("first")), (400, err_body(400, "not a valid model ID"))]) as server:
        client, waits = _second_look_client(server)
        ask(client)
        try:
            ask(client)
        except FatalRequestError:
            pass
        else:
            raise AssertionError("an OpenRouter 400 must be fatal at once")
        assert waits == []
    with serving([(200, ok_body("first")), (401, err_body(401, "bad key"))]) as server:
        client, waits = make_client(server)  # 127.0.0.1: not OpenRouter, so no second look
        assert not client.openrouter
        ask(client)
        try:
            ask(client)
        except FatalRequestError:
            pass
        else:
            raise AssertionError("a local server's 401 must be fatal at once")
        assert waits == []
    # (g) a 401 at the very first request with no passed start-up check is fatal at once (a wrong key file)
    with serving([(401, err_body(401, "User not found."))]) as server:
        client, waits = _second_look_client(server)
        try:
            ask(client)
        except FatalRequestError:
            pass
        else:
            raise AssertionError("a first-request 401 must be fatal")
        assert waits == []


def test_key_usage_reads_the_billed_total_and_never_raises():
    with serving(key_usage=12.25) as server:
        client, _ = _second_look_client(server)
        assert client.key_usage() == 12.25
    with serving(key_status=500) as server:
        client, _ = _second_look_client(server)
        assert client.key_usage() is None
    with serving() as server:
        client, _ = make_client(server)  # not OpenRouter: no GET at all
        assert client.key_usage() is None and server.get_paths == []


def test_durable_disk_cache_forces_each_line_to_disk():
    import cp.discard as discard

    calls = []
    saved = discard.full_fsync
    discard.full_fsync = lambda fd: calls.append(fd)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            c = clients.DiskCache(Path(tmp) / "a.jsonl", durable=True)
            c.put("k1", {"flag": True})
            c.put("k2", {"flag": False})
            assert len(calls) == 2
            plain = clients.DiskCache(Path(tmp) / "b.jsonl")
            plain.put("k", 1)
            assert len(calls) == 2
            assert clients.DiskCache(Path(tmp) / "a.jsonl").data == {"k1": {"flag": True}, "k2": {"flag": False}}
    finally:
        discard.full_fsync = saved


def test_local_server_404_after_ready_waits_for_the_supervisor():
    """Seen live 2026-12-22: a local mlx_lm.server whose generation thread died (Metal out of memory) answers
    HTTP 404 until scripts/run_response_server.sh restarts it. After the server was seen ready that must wait
    (R3), not stop the run; before it was ever ready a 404 stays fatal."""
    script = [(404, err_body(404, "Not Found"))] * 3
    with serving(script=script) as server:
        client = ChatClient(server.url, "default_model", max_retries=None, max_backoff=600.0, name="response",
                            timeout=5.0, temperature=1.0, max_tokens=16)
        waits = []
        client._sleep = waits.append
        client.wait_until_ready(timeout=5.0)
        assert ask(client).text == "hello"
        assert len(waits) == 3 and all(w > 0 for w in waits)
    with serving(script=[(404, err_body(404, "Not Found"))]) as server:
        client = ChatClient(server.url, "default_model", max_retries=None, max_backoff=600.0, name="response",
                            timeout=5.0, temperature=1.0, max_tokens=16)
        client._sleep = lambda w: None
        try:
            ask(client)
        except FatalRequestError:
            pass
        else:
            raise AssertionError("a 404 before the server was ever ready must stay fatal")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
