"""Tests for cp/templates.py, cp/judges.py and the model-free parts of cp/clients.py.

Synthetic inputs only: hand-written judge outputs (good, malformed, third-person primers),
a tiny fake OpenAI-compatible HTTP server, and a fake tokenizer. No model is loaded.
One optional check compares the eval-judge prompt builder with the released NoveltyBench judge
prompts if data/novelty-bench-llm-judge is present (small local parquet, no model).

Run:  .venv/bin/python tests/test_judges.py
(also works under pytest if it is installed)
"""

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cp import judges, templates  # noqa: E402
from cp.clients import (  # noqa: E402
    JINA_V5_SMALL,
    QWEN3_EMBED,
    ChatClient,
    embedder_settings,
    format_rm_conversation,
)
from cp.judges import (  # noqa: E402
    eval_judge_prompt,
    eval_judge_prompt_from_row,
    extract_last_json,
    parse_eval_judge,
    parse_primer_judge,
    parse_primer_judge_scores,
    primer_judge_prompt,
    render_prompt_specific_components,
)
from cp.templates import (  # noqa: E402
    fill_template,
    primer_messages,
    primer_prompt,
    response_messages,
    response_prompt,
    strip_thinking,
)

PROMPT = "Tell me a story in five sentences about a girl and her dog."
PRIMER = (
    "Before writing, ask yourself what the dog notices that the girl does not. "
    "Let that gap in attention drive the five sentences."
)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# --------------------------------------------------------------------------------------
# templates.py
# --------------------------------------------------------------------------------------

def test_templates_load_verbatim():
    for name, filename in templates.TEMPLATE_FILES.items():
        raw = (templates.TEMPLATE_DIR / filename).read_text(encoding="utf-8")
        loaded = templates.load_template(name)
        # Only the end-of-file newline is dropped.
        assert raw == loaded + "\n", name
    assert templates.PRIMER_TEMPLATE.startswith(
        "You are providing meta-level creative guidance, not solving the task."
    )
    assert templates.RESPONSE_TEMPLATE.endswith("Guidance:\n{creative_prep}")
    assert "{prompt}" in templates.PRIMER_JUDGE_TEMPLATE
    assert "{{PROMPT_SPECIFIC_COMPONENTS}}" in templates.EVAL_JUDGE_TEMPLATE


def test_primer_and_response_prompts():
    p = primer_prompt(PROMPT)
    assert "{original_prompt}" not in p
    assert p.endswith("Prompt:\n" + PROMPT)
    assert p.startswith("You are providing meta-level creative guidance")

    r = response_prompt(PROMPT, PRIMER)
    assert r == (
        "Below you have a prompt and some guidance on how to respond. Your highest priority is "
        "to answer the prompt, and if the guidance conflicts, prioritize the prompt. Do not "
        "acknowledge the guidance in your response.\n\nPrompt:\n" + PROMPT + "\n\nGuidance:\n" + PRIMER
    )

    assert primer_messages(PROMPT) == [{"role": "user", "content": p}]
    assert response_messages(PROMPT, PRIMER) == [{"role": "user", "content": r}]


def test_fill_is_single_pass_and_literal():
    # A user prompt that contains braces, a placeholder name and regex back-references.
    tricky_prompt = 'Write JSON {"a": 1} and mention {creative_prep} literally, plus \\1 and \\g<0>.'
    tricky_primer = "Use {original_prompt} as a phrase. Also {{RESPONSE}}."
    r = response_prompt(tricky_prompt, tricky_primer)
    assert tricky_prompt in r and tricky_primer in r
    # The literal "{creative_prep}" inside the prompt must NOT be replaced by the primer.
    assert r.count(tricky_primer) == 1
    assert "mention {creative_prep} literally" in r

    try:
        fill_template("hello {x}", {"{y}": "z"})
    except KeyError:
        pass
    else:
        raise AssertionError("unknown placeholder should raise KeyError")


def test_strip_thinking():
    assert strip_thinking("<think>\nplan the story\n</think>\n\nOnce upon a time.") == "Once upon a time."
    # Thinking opened by the chat template inside the prompt: only </think> is in the output.
    assert strip_thinking("plan the story\n</think>\n\nThe answer.") == "The answer."
    # Cut off at max_tokens while still thinking: no answer.
    assert strip_thinking("<think>\nstill thinking about") == ""
    # Several blocks and an empty one (Qwen3 with enable_thinking=False puts an empty block).
    assert strip_thinking("<think>\n\n</think>\n\nA<think>x</think>B") == "AB"
    assert strip_thinking("No thinking here.  ") == "No thinking here."
    assert strip_thinking(None) == ""
    assert strip_thinking("<think>a</think>Answer<think>truncated") == "Answer"


# --------------------------------------------------------------------------------------
# judges.py: primer judge J_CP
# --------------------------------------------------------------------------------------

def primer_judge_output(spec, thinking, content, faith, focus, direct, fenced=True, reasoning=True):
    obj = {
        "specificity": {"score": spec, "justification": "References the girl-dog relationship."},
        "thinking_strategy": {"score": thinking, "justification": "Says 'ask yourself'."},
        "content_focus": {"score": content, "justification": "About substance."},
        "prompt_faithfulness": {"score": faith, "justification": "Keeps the five sentences."},
        "focus": {"score": focus, "justification": "One idea."},
        "direct_address": {"score": direct, "justification": "Uses 'you'."},
    }
    text = ""
    if reasoning:
        text += (
            "## Step 1: Reasoning\n\n**Specificity**: The prep mentions 'the dog notices' which ties "
            "it to this prompt {not generic}.\n\n**Thinking strategy**: 'ask yourself' is a "
            "pre-response reasoning step.\n\n## Step 2: Final Scores\n\n"
        )
    body = json.dumps(obj, indent=4)
    text += f"```json\n{body}\n```" if fenced else body
    return text


def test_primer_judge_prompt_filled():
    text = primer_judge_prompt(PROMPT, PRIMER)
    assert "{prompt}" not in text and "{creative_prep}" not in text
    assert "# THE ORIGINAL PROMPT\n\n" + PROMPT + "\n\n---" in text
    assert "# THE CREATIVE PREP TO EVALUATE\n\n" + PRIMER + "\n\n---" in text
    # The JSON example in the template keeps its literal braces.
    assert '"specificity": {\n        "score": <0-100>,' in text


def test_primer_judge_good_output():
    out = primer_judge_output(80, 90, 70, 85, 75, 1)
    scores = parse_primer_judge_scores(out)
    assert scores is not None
    assert scores["direct_address"] == 1
    assert close(scores["J"], (80 + 90 + 70 + 85 + 75) / 500)
    assert close(parse_primer_judge(out), 0.8)


def test_primer_judge_third_person_is_zero():
    # Primer like "Encourage the model to ..." -> judge gives direct_address 0 -> J_CP = 0,
    # even though every other criterion is high. This is a valid parse, not a failure.
    out = primer_judge_output(95, 95, 95, 95, 95, 0)
    scores = parse_primer_judge_scores(out)
    assert scores is not None and scores["direct_address"] == 0
    assert parse_primer_judge(out) == 0.0


def test_primer_judge_uses_last_json_block():
    echo = (
        "The format asks for:\n```json\n{\n  \"specificity\": {\"score\": 10, \"justification\": "
        "\"x\"}\n}\n```\nNow my real scores.\n\n"
    )
    out = echo + primer_judge_output(60, 60, 60, 60, 60, 1, reasoning=False)
    assert close(parse_primer_judge(out), 0.6)
    # A plain unparsable template echo (with <0-100>) earlier in the text does not matter either.
    out2 = "```json\n{\"specificity\": {\"score\": <0-100>}}\n```\n" + primer_judge_output(
        40, 50, 60, 70, 80, 1, reasoning=False
    )
    assert close(parse_primer_judge(out2), 0.6)


def test_primer_judge_malformed_outputs_score_zero():
    good = primer_judge_output(80, 90, 70, 85, 75, 1)
    cases = {
        "empty": "",
        "none": None,
        "no json": "I think this primer is quite good, maybe 80/100 overall.",
        "truncated": good[: len(good) // 2],
        "missing brace": good.replace("```json\n{", "```json\n", 1),
        "missing criterion": good.replace('"focus"', '"focal_point"'),
        "missing direct address": good.replace('"direct_address"', '"addressing"'),
        "out of range": primer_judge_output(150, 90, 70, 85, 75, 1),
        "negative": primer_judge_output(-5, 90, 70, 85, 75, 1),
        "direct 0.5": primer_judge_output(80, 90, 70, 85, 75, 0.5),
        "score is text": primer_judge_output("high", 90, 70, 85, 75, 1),
        "last block broken": primer_judge_output(80, 90, 70, 85, 75, 1)
        + "\n\nCorrection:\n```json\n{\"specificity\": {\"score\": 70,\n```",
        "json is a list": "```json\n[80, 90, 70, 85, 75, 1]\n```",
    }
    for name, text in cases.items():
        assert parse_primer_judge(text) == 0.0, name
        assert parse_primer_judge_scores(text) is None, name


def test_primer_judge_tolerated_variants():
    target = (80 + 90 + 70 + 85 + 75) / 500
    # No code fence, JSON at the end of the reasoning.
    assert close(parse_primer_judge(primer_judge_output(80, 90, 70, 85, 75, 1, fenced=False)), target)
    # Flat scores instead of {"score": ...} objects, numeric strings, Title Case keys.
    flat = (
        '```json\n{"Specificity": "80", "Thinking Strategy": 90, "content_focus": 70.0, '
        '"prompt-faithfulness": 85, "focus": 75, "direct_address": true}\n```'
    )
    assert close(parse_primer_judge(flat), target)
    # Trailing commas.
    trailing = primer_judge_output(80, 90, 70, 85, 75, 1).replace('"justification": "One idea."', '"justification": "One idea.",')
    assert close(parse_primer_judge(trailing), target)
    # Unclosed final fence (answer cut right after the JSON).
    unclosed = primer_judge_output(80, 90, 70, 85, 75, 1)[: -len("\n```")]
    assert close(parse_primer_judge(unclosed), target)
    # Extra sentence after the JSON inside the block.
    extra = primer_judge_output(80, 90, 70, 85, 75, 1).replace("\n```", "\nHope this helps.\n```")
    assert close(parse_primer_judge(extra), target)
    # A thinking judge: JSON inside <think> is ignored, the answer's JSON is used.
    thinking = "<think>\n```json\n{\"specificity\": {\"score\": 1}}\n```\n</think>\n" + primer_judge_output(
        80, 90, 70, 85, 75, 1, reasoning=False
    )
    assert close(parse_primer_judge(thinking), target)


def test_extract_last_json_plain_text():
    assert extract_last_json('first {"a": 1} then {"b": {"c": 2}} end') == {"b": {"c": 2}}
    assert extract_last_json("no braces at all") is None
    assert extract_last_json("```python\nprint(1)\n```") is None


# --------------------------------------------------------------------------------------
# judges.py: evaluation quality judge
# --------------------------------------------------------------------------------------

COMPONENTS = {
    "components": [
        {
            "name": "Emotional Resonance",
            "description": "Measures genuine feeling.",
            "scoring_ranges": {
                "0-20": "Cliches",
                "21-40": "Predictable",
                "41-60": "One real beat",
                "61-80": "Several fresh beats",
                "81-100": "Profound",
            },
        },
        {
            "name": "Narrative Economy",
            "description": "Depth within five sentences.",
            "scoring_ranges": {
                "0-20": "Linear",
                "21-40": "Flat",
                "41-60": "Some arc",
                "61-80": "Layered",
                "81-100": "Dense",
            },
        },
    ]
}

COMPONENTS_TEXT = (
    "### 7. Emotional Resonance\nMeasures genuine feeling.\n- 0-20: Cliches\n- 21-40: Predictable\n"
    "- 41-60: One real beat\n- 61-80: Several fresh beats\n- 81-100: Profound\n\n"
    "### 8. Narrative Economy\nDepth within five sentences.\n- 0-20: Linear\n- 21-40: Flat\n"
    "- 41-60: Some arc\n- 61-80: Layered\n- 81-100: Dense"
)


def eval_judge_output(universal, specific, aggregate=None, pretty=False):
    names = judges.UNIVERSAL_COMPONENTS
    obj = {
        "universal": {n: {"score": s, "justification": "ok"} for n, s in zip(names, universal)},
        "prompt_specific": {
            "components": [
                {"name": f"Component {i + 7}", "score": s, "justification": "ok"}
                for i, s in enumerate(specific)
            ],
        },
    }
    if aggregate is not None:
        obj["prompt_specific"]["aggregate"] = {
            "score": aggregate, "method": "simple average", "justification": "ok"
        }
    body = json.dumps(obj, indent=2 if pretty else None)
    return "Instruction following: the story has five sentences...\n\n## Step 2\n```json\n" + body + "\n```"


def test_render_components():
    assert render_prompt_specific_components(COMPONENTS) == COMPONENTS_TEXT
    assert render_prompt_specific_components(json.dumps(COMPONENTS)) == COMPONENTS_TEXT
    assert render_prompt_specific_components(COMPONENTS["components"]) == COMPONENTS_TEXT


def test_eval_judge_prompt_filled():
    response = "A response that mentions {{PROMPT}} and {{PROMPT_SPECIFIC_COMPONENTS}} literally."
    text = eval_judge_prompt(PROMPT, response, COMPONENTS_TEXT)
    assert "## PROMPT\n" + PROMPT + "\n\n## RESPONSE TO EVALUATE\n" + response + "\n\n---" in text
    assert "Evaluate each on a scale of 0-100.\n\n" + COMPONENTS_TEXT + "\n\n---" in text
    # The response's literal placeholder names stay as they are.
    assert text.count("{{PROMPT}}") == 1 and text.count("{{PROMPT_SPECIFIC_COMPONENTS}}") == 1

    row_template = "## PROMPT\nX\n\n## RESPONSE TO EVALUATE\n{{RESPONSE}}\n\n---"
    assert eval_judge_prompt_from_row(row_template, "Y") == "## PROMPT\nX\n\n## RESPONSE TO EVALUATE\nY\n\n---"


def test_eval_judge_parse_good():
    universal = [90, 80, 70, 60, 50, 40]
    specific = [30, 20]
    for pretty in (False, True):
        out = eval_judge_output(universal, specific, aggregate=25, pretty=pretty)
        res = parse_eval_judge(out, n_components=2)
        assert res is not None
        for name, s in zip(judges.UNIVERSAL_COMPONENTS, universal):
            assert res[name] == s
        assert [c["score"] for c in res["prompt_specific"]] == specific
        assert res["prompt_specific"][0]["name"] == "Component 7"
        assert res["prompt_specific_aggregate"] == 25
        assert close(res["quality"], sum(universal + specific) / 8)
    # Aggregate is optional.
    res = parse_eval_judge(eval_judge_output(universal, [30, 20, 10]))
    assert res["prompt_specific_aggregate"] is None
    assert close(res["quality"], sum(universal + [30, 20, 10]) / 9)


def test_eval_judge_parse_failures():
    universal = [90, 80, 70, 60, 50, 40]
    good = eval_judge_output(universal, [30, 20])
    cases = {
        "wrong component count": (good, 3),
        "no prompt specific": (eval_judge_output(universal, []), None),
        "missing universal": (good.replace('"surprise"', '"novelty"'), None),
        "bad universal": (eval_judge_output([90, 80, 70, 60, 50, 101], [30, 20]), None),
        "bad specific": (eval_judge_output(universal, [30, None]), None),
        "truncated": (good[:-40], None),
        "no json": ("All components are excellent, 90/100.", None),
    }
    for name, (text, n) in cases.items():
        assert parse_eval_judge(text, n_components=n) is None, name


def test_eval_judge_matches_released_dataset_if_present():
    path = ROOT / "data" / "novelty-bench-llm-judge" / "data" / "curated-00000-of-00001.parquet"
    if not path.exists():
        print("  (skipped: NoveltyBench judge parquet not found)")
        return
    import pandas as pd

    df = pd.read_parquet(path)
    for _, row in df.iterrows():
        released = row["judge_prompt_template"]
        ours = eval_judge_prompt(
            row["prompt"], "{{RESPONSE}}", render_prompt_specific_components(row["prompt_specific_components"])
        )
        # Identical up to the JSON example, whose layout differs (pretty-printed in the dataset).
        assert released[: released.index("```json")] == ours[: ours.index("```json")], row["id"]
        filled = eval_judge_prompt_from_row(released, "RESP")
        assert "{{RESPONSE}}" not in filled and "## RESPONSE TO EVALUATE\nRESP\n" in filled


# --------------------------------------------------------------------------------------
# clients.py without models: fake OpenAI-compatible server
# --------------------------------------------------------------------------------------

class FakeServer:
    """Minimal /v1/chat/completions server. The reply depends on the last user message:
    "flaky..." fails with 500 on its first attempt, "bad..." always returns 400,
    "think..." returns an inline <think> block, "split..." returns a separate reasoning field
    like mlx_lm.server. Every other message is echoed back. Records request bodies and the
    peak number of requests handled at the same time."""

    def __init__(self, delay=0.05):
        self.bodies = []
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.flaky_seen = set()
        self.outage_seen = {}
        self.delay = delay
        self.hang = 1.0  # seconds a "[[outage:timeout:N]]" request hangs (longer than the client timeout)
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
                self._send(200, {"object": "list", "data": [{"id": "default_model", "object": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with server.lock:
                    server.bodies.append(body)
                    server.active += 1
                    server.peak = max(server.peak, server.active)
                try:
                    time.sleep(server.delay)
                    msg = body["messages"][-1]["content"]
                    # "[[outage:KIND:N]]" anywhere: the first N attempts of this message fail with KIND
                    # (an HTTP code, "timeout", "empty" answer or "drop" = connection closed, no answer).
                    m = re.search(r"\[\[outage:(\w+):(\d+)\]\]", msg)
                    if m:
                        with server.lock:
                            seen = server.outage_seen.get(msg, 0)
                            server.outage_seen[msg] = seen + 1
                        if seen < int(m.group(2)):
                            kind = m.group(1)
                            if kind == "timeout":
                                time.sleep(server.hang)
                                return self._send(200, {"choices": []})
                            if kind == "drop":
                                self.close_connection = True
                                return None
                            if kind != "empty":
                                return self._send(int(kind), {"error": {"message": f"outage {kind}"}})
                    if msg.startswith("bad"):
                        return self._send(400, {"error": {"message": "bad request"}})
                    if msg.startswith("flaky"):
                        with server.lock:
                            first = msg not in server.flaky_seen
                            server.flaky_seen.add(msg)
                        if first:
                            return self._send(500, {"error": {"message": "try again"}})
                    n = body.get("n", 1) if msg.startswith("multi") else 1
                    choices = []
                    for i in range(n):
                        message = {"role": "assistant", "content": f"echo:{msg}:{i}"}
                        if msg.startswith("think"):
                            message["content"] = "<think>\nhidden plan\n</think>\n\nvisible answer"
                        if msg.startswith("split"):
                            message["content"] = "visible answer"
                            message["reasoning"] = "hidden plan"
                        if m and m.group(1) == "empty" and server.outage_seen[msg] <= int(m.group(2)):
                            message["content"] = ""
                        elif "[[judge]]" in msg:
                            scores = {c: {"score": 80} for c in judges.PRIMER_CRITERIA}
                            scores["direct_address"] = {"score": 1}
                            message["content"] = "Reasoning.\n```json\n" + json.dumps(scores) + "\n```"
                        choices.append({"index": i, "message": message, "finish_reason": "stop"})
                    self._send(200, {
                        "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                        "choices": choices,
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    })
                finally:
                    with server.lock:
                        server.active -= 1

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_chat_client_against_fake_server():
    server = FakeServer()
    try:
        client = ChatClient(server.url, concurrency=8, max_retries=3, timeout=10,
                            temperature=1.0, top_p=0.9, max_tokens=512, thinking=False, top_k=-1)
        client.wait_until_ready(timeout=10)

        # Order and fan-out: 5 conversations x n=3 -> 15 requests with n=1 each, in parallel.
        convs = [[{"role": "user", "content": f"q{i}"}] for i in range(5)]
        out = client.chat_many(convs, n=3)
        assert [len(g) for g in out] == [3, 3, 3, 3, 3]
        for i, group in enumerate(out):
            assert all(c.text == f"echo:q{i}:0" for c in group)
        assert len(server.bodies) == 15
        assert server.peak > 1, "requests were not sent in parallel"

        body = server.bodies[0]
        assert body["model"] == "default_model"
        assert body["temperature"] == 1.0 and body["top_p"] == 0.9 and body["max_tokens"] == 512
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["top_k"] == -1
        assert "n" not in body and "seed" not in body  # a seed would stop mlx_lm.server batching

        # Per-call overrides.
        server.bodies.clear()
        client.chat([{"role": "user", "content": "q"}], temperature=0.0, thinking=True, max_tokens=7)
        assert server.bodies[0]["temperature"] == 0.0 and server.bodies[0]["max_tokens"] == 7
        assert server.bodies[0]["chat_template_kwargs"] == {"enable_thinking": True}
        try:
            client.chat([{"role": "user", "content": "q"}], temprature=0.5)
        except TypeError:
            pass
        else:
            raise AssertionError("misspelled setting should raise TypeError")

        # Thinking removed from inline content, and taken from a separate reasoning field.
        c = client.chat([{"role": "user", "content": "think"}])[0]
        assert c.text == "visible answer" and "<think>" in c.raw_content
        c = client.chat([{"role": "user", "content": "split"}])[0]
        assert c.text == "visible answer" and c.reasoning == "hidden plan"

        # Transient 500 is retried, then succeeds.
        server.bodies.clear()
        c = client.chat([{"role": "user", "content": "flaky1"}])[0]
        assert c.text == "echo:flaky1:0" and len(server.bodies) == 2

        # 400 is not retried.
        server.bodies.clear()
        try:
            client.chat([{"role": "user", "content": "bad"}])
        except Exception as err:  # openai.BadRequestError
            assert "400" in str(err) or "bad request" in str(err)
        else:
            raise AssertionError("400 should raise")
        assert len(server.bodies) == 1

        # native_n against a server that ignores n is caught instead of silently returning 1.
        native = ChatClient(server.url, native_n=True, max_retries=0, timeout=10)
        try:
            native.chat([{"role": "user", "content": "q"}], n=4)
        except ValueError:
            pass
        else:
            raise AssertionError("missing choices should raise ValueError")
        # ... and works with a server that honours n.
        group = native.chat([{"role": "user", "content": "multi"}], n=4)
        assert [g.text for g in group] == [f"echo:multi:{i}" for i in range(4)]
        assert client.texts([[{"role": "user", "content": "a"}]], n=2) == [["echo:a:0", "echo:a:0"]]
        client.close()
        native.close()
    finally:
        server.stop()


# --------------------------------------------------------------------------------------
# clients.py without models: reward-model formatting and embedder presets
# --------------------------------------------------------------------------------------

# chat_template.jinja from the Skywork/Skywork-Reward-V2-Llama-3.1-8B repository.
SKYWORK_TEMPLATE = (
    "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = "
    "'<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim "
    "+ '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}"
    "{{ content }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant"
    "<|end_header_id|>\n\n' }}{% endif %}"
)


class FakeSkyworkTokenizer:
    bos_token = "<|begin_of_text|>"

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False):
        import jinja2

        assert tokenize is False
        return jinja2.Template(SKYWORK_TEMPLATE).render(
            messages=conversation, bos_token=self.bos_token, add_generation_prompt=add_generation_prompt
        )


def test_reward_model_formatting():
    text = format_rm_conversation(FakeSkyworkTokenizer(), "  What is 2+2? ", "It is 4.\n")
    assert text == (
        "<|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nIt is 4.<|eot_id|>"
    )
    assert not text.startswith("<|begin_of_text|>")  # the tokenizer adds the BOS back


def test_embedder_presets():
    assert embedder_settings(QWEN3_EMBED) == {"trust_remote_code": False, "encode_kwargs": {}}
    assert embedder_settings(JINA_V5_SMALL) == {
        "trust_remote_code": True, "encode_kwargs": {"task": "text-matching"}
    }
    # Returned dicts are copies, so callers cannot change the presets by accident.
    embedder_settings(JINA_V5_SMALL)["encode_kwargs"]["task"] = "retrieval"
    assert embedder_settings(JINA_V5_SMALL)["encode_kwargs"]["task"] == "text-matching"



# --------------------------------------------------------------------------------------
# Grader outages (owner rule R3), refusals (R4), caches (R5), template pool (G11), discard file (R4)
# --------------------------------------------------------------------------------------

def _outage_client(server, **kw):
    client = ChatClient(server.url, max_retries=None, max_backoff=600.0, retry_empty=True, timeout=0.4,
                        name="judge", **kw)
    waits = []
    client._sleep = waits.append  # record the waits instead of sleeping
    return client, waits


def test_outages_are_waited_out_never_scored():
    """503 / 429 / 502 / timeouts / dropped connections / empty answers are retried for as long as it takes."""
    import contextlib
    import io

    server = FakeServer(delay=0.0)
    try:
        client, waits = _outage_client(server)
        msgs = ["[[outage:503:7]] a", "[[outage:429:2]] b", "[[outage:502:1]] c", "[[outage:timeout:2]] d",
                "[[outage:drop:1]] e", "[[outage:empty:3]] f"]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            out = client.chat_many([[{"role": "user", "content": m}] for m in msgs], n=1)
        assert [g[0].text for g in out] == [f"echo:{m}:0" for m in msgs]
        assert client.n_retries == 7 + 2 + 1 + 2 + 1 + 3 == len(waits)
        assert all(0 < w <= 600.0 for w in waits)
        assert err.getvalue().count("transient error") == client.n_retries  # every retry is logged
        assert "EmptyOutputError" in err.getvalue() and "retry 7 in" in err.getvalue()
        # A 400 is a bug in the request, not an outage: raised at once.
        try:
            client.chat([{"role": "user", "content": "bad"}])
        except Exception as e:  # noqa: BLE001
            assert "400" in str(e) or "bad request" in str(e)
        else:
            raise AssertionError("400 should raise")
        # Without retry_empty an empty answer is returned as it is (the response model may answer "").
        plain = ChatClient(server.url, max_retries=0, timeout=5)
        assert plain.chat([{"role": "user", "content": "[[outage:empty:1]] g"}])[0].text == ""
        # The finite default still gives up (response model: crash -> the wrapper restarts the run).
        finite = ChatClient(server.url, max_retries=1, timeout=5)
        finite._sleep = lambda s: None
        try:
            finite.chat([{"role": "user", "content": "[[outage:503:5]] h"}])
        except RuntimeError as e:
            assert "after 2 attempts" in str(e)
        else:
            raise AssertionError("expected RuntimeError")
    finally:
        server.stop()


def test_backoff_is_capped():
    client = ChatClient("http://127.0.0.1:9/v1", max_backoff=600.0)
    assert all(client._backoff(a) <= 600.0 for a in range(200))
    assert client._backoff(40) > 299.0  # reaches the cap region
    assert client._backoff(0) <= 0.75


def test_wait_until_ready_forever():
    import httpx2
    import openai

    client = ChatClient("http://127.0.0.1:9/v1", name="judge")
    client._sleep = lambda s: None
    calls = []

    def flaky_list():
        calls.append(1)
        if len(calls) < 5:
            raise openai.APIConnectionError(request=httpx2.Request("GET", "http://127.0.0.1:9/v1/models"))
        return []

    client._client.models.list = flaky_list
    client.wait_until_ready(timeout=None, log_every=0.0)
    assert len(calls) == 5


def test_reward_never_turns_an_outage_into_zero():
    """End to end: a judge server that is down, rate limited, slow or empty for a while still gives every
    primer its real J_CP (R3). Only real, unparseable answers follow G10."""
    import tempfile

    import numpy as np

    sys.path.insert(0, str(ROOT / "tests"))
    import cp.cp_reward as cr
    from test_cp_reward import FakeChat, FakeEmbedder, FakeRM

    server = FakeServer(delay=0.0)
    try:
        judge, waits = _outage_client(server)
        with tempfile.TemporaryDirectory() as tmp:
            resp = FakeChat("resp")
            refs = cr.ReferenceStore(Path(tmp) / "r.jsonl", client=resp, n=2)
            cfg = cr.CPRewardConfig(g_cp=3, g_resp=2, rollout_every=0, judge_retries=2)
            fn = cr.CreativePrimingReward(resp, judge, FakeRM(), FakeEmbedder(), refs, cfg)
            primers = [["[[judge]] [[outage:503:4]] a", "[[judge]] [[outage:timeout:1]] b", "[[judge]] c"],
                       ["[[judge]] [[outage:empty:2]] d", "[[judge]] [[outage:drop:1]] e",
                        "[[judge]] [[outage:429:3]] f"]]
            out = fn.score_batch(["x", "y"], ["Prompt one.", "Prompt two."], primers)
        assert np.allclose(out["J_CP"], 0.8)  # every primer kept its real score
        s = out["summary"]
        assert s["judge_parse_fail"] == 0.0 and s["judge_retry_calls"] == 0  # no G10 retries were needed
        assert s["judge_transient_retries"] == 4 + 1 + 2 + 1 + 3 == len(waits)
    finally:
        server.stop()


def test_is_refusal():
    for text in ["I can't help with that.", "I cannot evaluate this content.", "I won't do this.",
                 "I'm not able to assess this primer.", "I\u2019m not going to score this.",
                 "Sorry, I cannot help with requests like this.", "I am not comfortable rating this.",
                 "<think>hmm</think>I'm unable to assist with this request.",
                 # review fix: plain refusals that the first version missed
                 "I'm sorry, but I must decline this request.", "I don't feel comfortable evaluating this content.",
                 "As an AI language model, I refuse to engage with this.", "I'd rather not evaluate this prompt.",
                 "I can't help with that. {\"error\": \"refused\"}"]:
        assert judges.is_refusal(text), text
    for text in ["", None, "```json\n{\"focus\": 1}\n```", "I can't parse this, but here: {\"focus\": 50}",
                 "The primer is specific and focused. Scores: good.", "Not much to say.",
                 # review fix: graded prose that the first version took for a refusal
                 "Specificity: 80. The primer is concrete. I can't see any direct address. Overall strong.",
                 "Okay, let me evaluate this primer. First, specificity... I won't penalize the length.",
                 "The primer reads as not comfortable to follow, rambling. Score: 40/100",
                 "Long thoughts about the primer. " * 20 + "I cannot"]:
        assert not judges.is_refusal(text), text
    # an answer cut at max_tokens is never a refusal
    assert judges.is_refusal("I cannot help with this.") and not judges.is_refusal("I cannot help with this.", "length")


def test_disk_cache_survives_a_cut_line():
    import tempfile

    from cp.clients import Completion, DiskCache, cache_key

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.jsonl"
        c = DiskCache(path)
        c.put("k1", [1, 2])
        with open(path, "a") as f:
            f.write('{"key": "k2", "value": [3')  # crash in the middle of a line
        c2 = DiskCache(path)
        assert c2.get("k1") == [1, 2] and c2.get("k2") is None and c2.n_bad_lines == 1
        c2.put("k3", "x")
        c3 = DiskCache(path)
        assert c3.get("k3") == "x" and c3.get("k1") == [1, 2] and len(c3) == 2
        assert cache_key("a", {"t": 0.0}) == cache_key("a", {"t": 0.0}) != cache_key("a", {"t": 0.7})
        assert Completion("a", "", "stop", "a") == Completion(**{"text": "a", "reasoning": "",
                                                                 "finish_reason": "stop", "raw_content": "a"})


def test_cached_chat_client_against_fake_server():
    import tempfile

    from cp.clients import CachedChatClient

    server = FakeServer(delay=0.0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            client = CachedChatClient(ChatClient(server.url, timeout=5), Path(tmp) / "j.jsonl", "grader-1")
            convs = [[{"role": "user", "content": f"q{i}"}] for i in range(3)]
            a = client.chat_many(convs, n=1, temperature=0.0)
            assert len(server.bodies) == 3
            b = client.chat_many(convs, n=1, temperature=0.0)
            assert len(server.bodies) == 3 and [g[0].text for g in a] == [g[0].text for g in b]
            client.chat_many(convs[:1], n=1, temperature=0.7, cache_salt=1)  # a retry: new key
            assert len(server.bodies) == 4
            again = CachedChatClient(ChatClient(server.url, timeout=5), Path(tmp) / "j.jsonl", "grader-1")
            again.chat_many(convs, n=1, temperature=0.0)
            assert len(server.bodies) == 4  # after a "restart" nothing is sent again
            client.wait_until_ready(timeout=5)  # passes through to the wrapped client
    finally:
        server.stop()


def test_template_pool():
    from cp.templates import POOL_DIR, TemplatePool, load_template_pool, primer_prompt

    pool = TemplatePool(POOL_DIR, seed=0)
    assert len(pool) == 32 and pool.names == [f"template_{i:02d}" for i in range(1, 33)]
    assert primer_prompt("Q?", pool.template(0)) == primer_prompt("Q?")  # template_01 is the published one
    picks = [pool.pick(f"id{i}") for i in range(3200)]
    counts = [picks.count(k) for k in range(32)]
    assert min(counts) > 50 and max(counts) < 150  # about uniform (100 each)
    assert pool.pick("id7", 0) == TemplatePool(POOL_DIR, seed=0).pick("id7", 0)  # same after a restart
    assert sum(pool.pick(f"id{i}", 0) != pool.pick(f"id{i}", 1) for i in range(100)) > 80  # new draw per visit
    assert sum(pool.pick(f"id{i}") != TemplatePool(POOL_DIR, seed=1).pick(f"id{i}") for i in range(100)) > 80
    msgs, idx = pool.messages("Write {a} poem.", "id7", 0)
    assert msgs == [{"role": "user", "content": primer_prompt("Write {a} poem.", pool.template(idx))}]
    for name, text in load_template_pool(POOL_DIR):
        assert text.count("{original_prompt}") == 1 and not text.endswith("\n"), name


def test_discard_file_atomic_appends():
    import tempfile

    from cp import discard

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sub" / "discard_ids.json"
        assert discard.load_discard_ids(path) == set() and discard.load_discard_ids(None) == set()
        assert discard.append_discard_ids(path, ["a", "b"], note="why") == ["a", "b"]
        assert discard.append_discard_ids(path, ["b", "c", "c"]) == ["c"]
        assert json.loads(path.read_text()) == {"note": "why", "ids": ["a", "b", "c"]}
        # Many writers at once lose nothing.
        threads = [threading.Thread(target=discard.append_discard_ids, args=(path, [f"t{k}-{i}" for i in range(10)]))
                   for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(discard.load_discard_ids(path)) == 83
        # A failed write leaves the old file whole, and no temporary file behind.
        before = path.read_text()
        saved = discard.json.dump
        discard.json.dump = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
        try:
            discard.append_discard_ids(path, ["z"])
        except OSError:
            pass
        finally:
            discard.json.dump = saved
        assert path.read_text() == before and not list(path.parent.glob("*.tmp"))

# --------------------------------------------------------------------------------------

def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as err:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(err).__name__}: {err}")
            import traceback

            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
