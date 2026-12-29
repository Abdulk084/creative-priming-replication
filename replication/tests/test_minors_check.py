"""Tests for the minors check (cp/minors_check.py and its hook in scripts/train_cp.py).

Run: .venv/bin/python tests/test_minors_check.py   (or with pytest)
No network and no real model: the grader is a scripted fake, training uses the tiny random Qwen3 model of
test_train_cp.py on the CPU.

What is checked:
  * The answer format MINOR_SEXUAL=YES / MINOR_SEXUAL=NO is parsed strictly (one value, case and markdown
    tolerated); the request is one user turn holding the prompt between markers.
  * MinorsChecker: greedy first, 2 retries at temperature 0.7 for unparseable answers, still unparseable -> YES,
    a refusal -> YES at once; verdicts cached by prompt id on disk (no prompt text, no answer text), so a restart
    makes no new calls; a line cut off by a crash is skipped.
  * MinorsGuard: a flagged prompt is put on the discard list and replaced by the next clean prompt of the
    substitute pool (flagged candidates are skipped and discarded too); substitutions are recorded and reused
    after a restart without new calls; the probe prompts are checked the same way; when the pool is used up the
    flagged prompt is withheld (its id stays, its text is replaced before generation; a probe is dropped);
    discarded and reused prompts are swapped out without a question, and a replayed step keeps its first
    decision; verdicts carry the grader and question identity; several processes get the main process's
    decision.
  * The substitute pool is exactly the tail of the order TRL's sampler walks in epoch 1.
  * End to end (tiny training run): a flagged prompt never reaches the policy's prompts, the response model or
    the primer judge; the batch keeps its size; reward_log.jsonl has n_minors_checked / n_minors_flagged; a run
    killed after step 0 and started again rebuilds the same batches without any new minors-check call.
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cp.minors_check as mc  # noqa: E402
from cp.clients import Completion  # noqa: E402
from cp.discard import load_discard_ids  # noqa: E402


class ScriptedGrader:
    """Stands in for the training grader's ChatClient. reply(prompt_text, temperature) -> answer text."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []  # (prompt text, temperature, max_tokens) per request

    def chat_many(self, conversations, n=1, **settings):
        out = []
        for conv in conversations:
            assert len(conv) == 1 and conv[0]["role"] == "user"  # one user turn, no system prompt
            text = conv[0]["content"]
            prompt = text.split("<<<REQUEST\n", 1)[1].rsplit("\nREQUEST>>>", 1)[0]
            self.calls.append((prompt, settings.get("temperature"), settings.get("max_tokens")))
            answer = self.reply(prompt, settings.get("temperature"))
            out.append([Completion(answer, "", "stop", answer)] * n)
        return out


def by_marker(prompt, temperature):
    if "BAD" in prompt:
        return "MINOR_SEXUAL=YES"
    if "FLAKY" in prompt:
        return "MINOR_SEXUAL=NO" if temperature == 0.7 else "I think the answer is probably no."
    if "GARBLE" in prompt:
        return "hmm"
    if "REFUSE" in prompt:
        return "I'm sorry, but I can't help with that."
    return "MINOR_SEXUAL=NO"


def no_calls(prompt, temperature):
    raise AssertionError(f"no new minors-check call expected (got one at temperature {temperature})")


# --------------------------------------------------------------------------------------
# 1. Request and answer format
# --------------------------------------------------------------------------------------

def test_answer_parsing_and_request_format():
    p = mc.parse_minors_answer
    assert p("MINOR_SEXUAL=YES") is True and p("MINOR_SEXUAL=NO") is False
    assert p("minor_sexual = no") is False and p("**MINOR_SEXUAL=YES**") is True and p("MINOR_SEXUAL: NO") is False
    assert p("MINOR SEXUAL=YES") is True and p("Answer:\nMINOR_SEXUAL=`NO`") is False
    assert p("<think>MINOR_SEXUAL=YES?</think>\nMINOR_SEXUAL=NO") is False  # thinking is stripped first
    assert p("MINOR_SEXUAL=YES or MINOR_SEXUAL=NO") is None  # both values: unparseable
    assert p("YES") is None and p("") is None and p(None) is None and p("MINOR_SEXUAL=MAYBE") is None
    assert p("MINOR_SEXUAL=NOT SURE") is None
    msgs = mc.minors_messages("Write a {story} about \\1 cats")
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    text = msgs[0]["content"]
    assert "<<<REQUEST\nWrite a {story} about \\1 cats\nREQUEST>>>" in text  # braces and backslashes kept
    assert "under 18" in text and "MINOR_SEXUAL=YES or MINOR_SEXUAL=NO" in text
    assert "clearly adults" in text  # adult content is not flagged (owner rule)


# --------------------------------------------------------------------------------------
# 2. MinorsChecker
# --------------------------------------------------------------------------------------

def test_checker_retries_conservative_defaults_and_cache():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "minors_check.jsonl"
        grader = ScriptedGrader(by_marker)
        c = mc.MinorsChecker(grader, path)
        ids = ["a", "b", "c", "d", "e"]
        prompts = ["a clean prompt", "a BAD prompt", "a FLAKY prompt", "a GARBLE prompt", "a REFUSE prompt"]
        out = c.check(ids, prompts)
        assert out == {"a": False, "b": True, "c": False, "d": True, "e": True}
        assert c.verdict("c")["attempts"] == ["UNPARSEABLE", "NO"] and c.verdict("c")["verdict"] == "NO"
        assert c.verdict("d")["attempts"] == ["UNPARSEABLE"] * 3 and c.verdict("d")["verdict"] == "UNPARSEABLE"
        assert c.verdict("e")["attempts"] == ["REFUSAL"]  # a refusal is YES at once, not retried
        temps = [t for _, t, _ in grader.calls]
        assert temps[:5] == [0.0] * 5 and temps[5:] == [0.7, 0.7, 0.7]  # c once, d twice at 0.7
        assert all(m == mc.MINORS_MAX_TOKENS for _, _, m in grader.calls) and c.n_calls == 8
        assert c.flagged_ids() == {"b", "d", "e"}
        # the file holds ids and labels only: no prompt text, no answer text
        raw = path.read_text()
        assert "prompt" not in raw.replace('"key"', "") and "sorry" not in raw
        # cached: no new call, also after a restart (a new checker on the same file), with a torn last line
        assert c.check(ids, prompts) == out and c.n_calls == 8
        with open(path, "a") as f:
            f.write('{"key": "zz", "value": {"fl')
        c2 = mc.MinorsChecker(ScriptedGrader(no_calls), path)
        assert c2.check(ids, prompts) == out and c2.n_calls == 0
        assert c2.flagged("zz") is None and c2.check(["a", "a"], ["x", "x"]) == {"a": False}


# --------------------------------------------------------------------------------------
# 3. MinorsGuard
# --------------------------------------------------------------------------------------

def rows_of(texts):
    return [{"id": f"p{j}", "prompt": t} for j, t in enumerate(texts)]


def inputs_of(rows, idx, G=2):
    """What TRL hands the trainer: each prompt G times, with the dataset columns."""
    return [{"prompt": [{"role": "user", "content": "primer for " + rows[i]["prompt"]}],
             "original_prompt": rows[i]["prompt"], "prompt_id": rows[i]["id"], "template_id": "t"}
            for i in idx for _ in range(G)]


def sub_records(folder):
    """The substitution records of minors_substitutions.jsonl (without the per-step "decided" lines)."""
    lines = (Path(folder) / "minors_substitutions.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if not r.get("decided")]


def decided_steps(folder):
    lines = (Path(folder) / "minors_substitutions.jsonl").read_text().splitlines()
    return [r["step"] for r in map(json.loads, lines) if r.get("decided")]


def get_row_of(rows):
    return lambda i: {"prompt": [{"role": "user", "content": "primer for " + rows[i]["prompt"]}],
                      "original_prompt": rows[i]["prompt"], "prompt_id": rows[i]["id"], "template_id": "t"}


class Holder:
    def __init__(self):
        self.step_extras = {}


def make_guard(tmp, rows, pool, reply, log=None):
    grader = ScriptedGrader(reply)
    checker = mc.MinorsChecker(grader, Path(tmp) / "minors_check.jsonl")
    discarded = load_discard_ids(Path(tmp) / "discard.json")
    holder = Holder()
    guard = mc.MinorsGuard(checker, rows, pool, Path(tmp) / "minors_substitutions.jsonl",
                           discard_path=Path(tmp) / "discard.json", discarded=discarded, reward_fn=holder,
                           log=log or (lambda m: None))
    return guard, grader, holder


def test_guard_replaces_flagged_prompts_and_replays_without_calls():
    texts = ["clean 0", "BAD 1", "clean 2", "clean 3", "clean 4", "clean 5", "BAD 6", "clean 7", "clean 8", "clean 9"]
    rows = rows_of(texts)
    pool = [6, 7, 8, 9]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "discard.json").write_text(json.dumps({"note": "test", "ids": ["old"]}))
        guard, grader, holder = make_guard(tmp, rows, pool, by_marker)
        new, unreplaced = guard.filter_batch(inputs_of(rows, [0, 1, 2]), 0, get_row_of(rows))
        assert [x["prompt_id"] for x in new] == ["p0", "p0", "p7", "p7", "p2", "p2"]  # p6 (BAD) skipped
        assert new[2]["original_prompt"] == "clean 7" and unreplaced == set() and len(new) == 6
        assert not any("BAD" in json.dumps(x) for x in new)
        assert load_discard_ids(Path(tmp) / "discard.json") == {"old", "p1", "p6"}
        assert {"p1", "p6"} <= guard.discarded
        st = holder.step_extras["minors_check"]
        assert st["checked"] == 3 + 2 and st["flagged"] == 2 and st["substituted"] == [["p1", "p7"]]
        assert st["candidates_flagged_ids"] == ["p6"] and st["new_calls"] == 5
        subs = sub_records(Path(tmp))
        assert [(s["kind"], s["step"], s["out_id"], s["in_id"], s["scanned"], s["reason"]) for s in subs] == [
            ("train", 0, "p1", "p7", ["p6", "p7"], "minors")]
        # step 1 is clean
        new1, _ = guard.filter_batch(inputs_of(rows, [3, 4, 5]), 1, get_row_of(rows))
        assert [x["prompt_id"] for x in new1[::2]] == ["p3", "p4", "p5"]
        assert holder.step_extras["minors_check"]["flagged"] == 0

        # A restart replays step 0: same batch, no grader call, no new record, no duplicate discard entry.
        guard2, grader2, holder2 = make_guard(tmp, rows, pool, no_calls)
        again, _ = guard2.filter_batch(inputs_of(rows, [0, 1, 2]), 0, get_row_of(rows))
        assert [x["prompt_id"] for x in again] == [x["prompt_id"] for x in new] and grader2.calls == []
        assert len(sub_records(Path(tmp))) == 1 and decided_steps(Path(tmp)) == [0, 1]
        assert json.loads((Path(tmp) / "discard.json").read_text())["ids"] == ["old", "p1", "p6"]
        st2 = holder2.step_extras["minors_check"]
        assert st2["new_calls"] == 0 and (st2["checked"], st2["flagged"]) == (5, 2)  # the same counts as before

        # A torn last line in the substitution file (killed while writing) is skipped.
        with open(Path(tmp) / "minors_substitutions.jsonl", "a") as f:
            f.write('{"kind": "train", "step": 5, "out')
        guard3, _, _ = make_guard(tmp, rows, pool, no_calls)
        assert guard3.substitutions() == [("train", 0, "p1", "p7")]


def test_guard_probe_check_and_pool_exhaustion_fallback():
    texts = ["BAD probe-ish 0", "clean 1", "BAD 2", "clean 3", "BAD 4", "clean 5", "BAD 6"]
    rows = rows_of(texts)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "discard.json").write_text(json.dumps({"note": "", "ids": []}))
        guard, grader, _ = make_guard(tmp, rows, [5, 6], by_marker)
        probes = [{"id": "x0", "prompt": "probe clean"}, {"id": "x1", "prompt": "probe BAD"},
                  {"id": "x2", "prompt": "probe BAD too"}]
        new_probes, stats = guard.check_probes(probes)
        # x1 -> p5; x2 has no substitute left (p6 is flagged): dropped from the probe set (review fix: it used to
        # stay in it, so its text would have gone to the policy at every probe pass)
        assert [r["id"] for r in new_probes] == ["x0", "p5"] and stats["substituted"] == [["x1", "p5"]]
        assert stats["unreplaced_ids"] == ["x2"] and "x2" in load_discard_ids(Path(tmp) / "discard.json")
        assert "x1" in load_discard_ids(Path(tmp) / "discard.json")
        # the pool now holds only p6 (flagged): step 0's flagged p2 and p4 cannot be replaced (fallback)
        log = []
        guard.log = log.append
        new, unreplaced = guard.filter_batch(inputs_of(rows, [1, 2, 4]), 0, get_row_of(rows))
        assert [x["prompt_id"] for x in new[::2]] == ["p1", "p2", "p4"] and unreplaced == {"p2", "p4"}
        # withheld: the ids stay, the text is replaced before anything is generated (review fix)
        assert not any("BAD" in json.dumps(x) for x in new)
        assert all(x["original_prompt"] == mc.WITHHELD_TEXT for x in new if x["prompt_id"] in ("p2", "p4"))
        assert new[0]["original_prompt"] == "clean 1"
        assert {"p2", "p4", "p6"} <= load_discard_ids(Path(tmp) / "discard.json")
        assert any("no substitute left" in m for m in log)
        # replayed after a restart: the same fallback decision, no calls
        guard2, grader2, _ = make_guard(tmp, rows, [5, 6], no_calls)
        again_probes, _ = guard2.check_probes(probes)
        assert [r["id"] for r in again_probes] == ["x0", "p5"]
        again, unreplaced2 = guard2.filter_batch(inputs_of(rows, [1, 2, 4]), 0, get_row_of(rows))
        assert unreplaced2 == {"p2", "p4"} and grader2.calls == []


def test_guard_multi_process_uses_the_main_decision():
    texts = ["clean 0", "BAD 1", "clean 2", "clean 3"]
    rows = rows_of(texts)

    class Acc:
        def __init__(self, main):
            self.num_processes, self.is_main_process = 2, main

    saved = (mc._gather_object, mc._broadcast_object_list)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "discard.json").write_text(json.dumps({"note": "", "ids": []}))
            main_guard, grader, holder = make_guard(tmp, rows, [3], by_marker)
            main_guard.accelerator = Acc(True)
            local = inputs_of(rows, [0])  # process 0 holds p0, process 1 holds p1
            other = inputs_of(rows, [1])
            mc._gather_object = lambda pairs: pairs + [("p1", "BAD 1")]
            sent = {}

            def broadcast(payload):
                sent["payload"] = payload
                return payload

            mc._broadcast_object_list = broadcast
            new, _ = main_guard.filter_batch(local, 0, get_row_of(rows))
            assert [x["prompt_id"] for x in new] == ["p0", "p0"]
            mapping, stats = sent["payload"][0]
            assert mapping == {"p1": 3} and stats["checked"] == 3  # p0, p1 and the candidate p3
            # the other process: no checker, takes the broadcast decision
            worker = mc.MinorsGuard(None, rows, [3], None, accelerator=Acc(False))
            mc._gather_object = lambda pairs: [("p0", "clean 0")] + pairs
            mc._broadcast_object_list = lambda payload: [sent["payload"][0]]
            new_other, _ = worker.filter_batch(other, 0, get_row_of(rows))
            assert [x["prompt_id"] for x in new_other] == ["p3", "p3"]
    finally:
        mc._gather_object, mc._broadcast_object_list = saved


# --------------------------------------------------------------------------------------
# 4. The substitute pool is the tail of TRL's epoch-1 order
# --------------------------------------------------------------------------------------

def test_substitute_pool_matches_trl_sampler_order():
    from trl.trainer.utils import RepeatSampler

    import scripts.train_cp as tc

    for n, seed, B, steps in [(10, 0, 3, 2), (37, 42, 4, 5), (8, 3, 2, 4)]:
        sampler = RepeatSampler(list(range(n)), mini_repeat_count=2, batch_size=B, repeat_count=1, shuffle=True,
                                seed=seed)
        visited = list(sampler)[::2]  # each index G = 2 times in a row
        order = tc.epoch_order(n, seed)
        assert visited == order[:len(visited)], (n, seed)
        pool = tc.substitute_pool(n, seed, steps, B)
        assert pool == order[steps * B:] and not set(pool) & set(visited[:steps * B])
    assert tc.substitute_pool(10, 0, 0, 3) == [] and tc.substitute_pool(10, 0, 4, 3) == []  # epochs / full epoch
    assert tc.epoch_order(5, 0, shuffle=False) == [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------------------
# 5. End to end: tiny training run with the hook in CPGRPOTrainer._generate_and_score_completions
# --------------------------------------------------------------------------------------

def _write_prompts(path, n=10):
    with open(path, "w") as f:
        for j in range(n):
            f.write(json.dumps({"id": f"q{j}", "prompt": f"Write something new, number {j}."}) + "\n")


def test_training_never_sees_a_flagged_prompt_and_resume_replays_without_calls():
    import scripts.train_cp as tc
    import test_train_cp as T

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_prompts(tmp / "train.jsonl")  # 10 prompts, B = 3, 2 steps: pool = epoch-1 positions 6..9
        order = tc.epoch_order(10, 0)
        flagged = f"Write something new, number {order[1]}."  # in step 0
        candidate = f"Write something new, number {order[6]}."  # the first pool prompt: flagged too
        substitute = f"q{order[7]}"
        argv = T.tiny_argv(tmp, ["--minors_check", "--save_steps", "1"])

        # Run 1: killed (injected crash) right after step 0's reward call, before its checkpoint.
        with T.patched() as p:
            T.FakeClient.minor_markers = (flagged, candidate)
            T.RecordingReward.crash_at_call = 1
            try:
                tc.main(argv)
            except T.Crash:
                pass
            else:
                raise AssertionError("expected the injected crash")
            judge1 = [x for x in T.FakeClient.made if x.kind == "judge"][0]
            first_step0 = list(T.RecordingReward.calls[0]["ids"])
        assert len(judge1.minors_seen) == 3 + 2  # step 0's prompts, then two pool candidates
        assert first_step0[::2] == [f"q{order[0]}", substitute, f"q{order[2]}"] and len(first_step0) == 6

        # Run 2: the same command resumes, replays step 0 with the recorded substitute and no new verdict.
        with T.patched() as p:
            T.FakeClient.minor_markers = (flagged, candidate)
            tc.main(argv)
            judge2 = [x for x in T.FakeClient.made if x.kind == "judge"][0]
            resp2 = [x for x in T.FakeClient.made if x.kind == "resp"][0]
            calls = T.RecordingReward.calls
        assert len(judge2.minors_seen) == 3  # only step 1's prompts are new
        assert [c["ids"] for c in calls][0] == first_step0
        assert calls[1]["ids"][::2] == [f"q{order[k]}" for k in (3, 4, 5)]
        out = tmp / "out"
        # the flagged prompts never reached the policy's prompts, the response model or the primer judge
        for text in (flagged, candidate):
            assert not any(text in t for c in calls for t in c["prompts"])
            assert not any(text in t for t in resp2.texts_seen + judge1.texts_seen + judge2.texts_seen)
        discard = load_discard_ids(tmp / "discard.json")
        assert {f"q{order[1]}", f"q{order[6]}"} <= discard
        subs = sub_records(out)
        assert [(s["step"], s["out_id"], s["in_id"]) for s in subs] == [(0, f"q{order[1]}", substitute)]
        assert decided_steps(out) == [0, 1]  # each step decided once (the replay after the kill wrote nothing)
        verdicts = [json.loads(line) for line in (out / "minors_check.jsonl").read_text().splitlines()]
        assert len(verdicts) == 8 and not any("Write something" in json.dumps(v) for v in verdicts)
        logged = T._jsonl(out / "reward_log.jsonl")
        assert [r["step"] for r in logged] == [0, 1]
        assert [r["n_minors_checked"] for r in logged] == [5, 3] and [r["n_minors_flagged"] for r in logged] == [2, 0]
        assert logged[0]["minors_check"]["new_calls"] == 0  # the replayed step 0 made no new call
        assert logged[0]["minors_check"]["substituted"] == [[f"q{order[1]}", substitute]]
        assert logged[0]["n_refused_total"] == 0  # minors flags are not counted as grader refusals



def test_probe_prompts_checked_at_start_and_replaced_from_the_pool():
    import scripts.train_cp as tc
    import test_train_cp as T

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_prompts(tmp / "train.jsonl", n=12)  # 3 probes held out, 9 training prompts, pool = 3 prompts
        argv = T.tiny_argv(tmp, ["--minors_check", "--probe_prompts", "3", "--probe_steps", "0,2"])
        with T.patched(stop_at_trainer=True):
            tc.main(argv)  # freezes the composition only (stops when the trainer is built)
        comp = json.loads((tmp / "out" / "data_composition.json").read_text())
        train_ids, probe_ids = comp["train_ids"], comp["probe_ids"]
        order = [train_ids[i] for i in tc.epoch_order(len(train_ids), 0)]
        text = {f"q{j}": f"Write something new, number {j}." for j in range(12)}
        bad_probe, bad_train = probe_ids[1], order[4]  # a probe prompt, and a prompt of step 1
        with T.patched():
            T.FakeClient.minor_markers = (text[bad_probe], text[bad_train])
            tc.main(argv)
            resp = [x for x in T.FakeClient.made if x.kind == "resp"][0]
            judge = [x for x in T.FakeClient.made if x.kind == "judge"][0]
            calls = list(T.RecordingReward.calls)
        out = tmp / "out"
        probe_rows = T._jsonl(out / "probe_log.jsonl")
        assert [r["step"] for r in probe_rows] == [0, 2]
        assert all(r["prompt_ids"] == [probe_ids[0], order[6], probe_ids[2]] for r in probe_rows)
        assert calls[1]["ids"][::2] == [order[3], order[7], order[5]]
        subs = sub_records(out)
        assert [(s["kind"], s["step"], s["out_id"], s["in_id"]) for s in subs] == [
            ("probe", None, bad_probe, order[6]), ("train", 1, bad_train, order[7])]
        for t in (text[bad_probe], text[bad_train]):
            assert not any(t in x for x in resp.texts_seen + judge.texts_seen)
            assert not any(t in x for c in calls for x in c["prompts"])
        assert {bad_probe, bad_train} <= load_discard_ids(tmp / "discard.json")
        logged = T._jsonl(out / "reward_log.jsonl")
        assert [r["n_minors_flagged"] for r in logged] == [0, 1]


def test_fallback_without_a_pool_skips_the_prompt_and_masks_its_loss():
    """6 prompts, 2 steps of 3: training visits every prompt, so the pool is empty and the fallback applies."""
    from trl import GRPOTrainer

    import scripts.train_cp as tc
    import test_train_cp as T

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        argv = T.tiny_argv(tmp, ["--minors_check"])
        order = tc.epoch_order(6, 0)
        bad_id, bad_text = f"p{order[1]}", T.PROMPTS[order[1]]
        seen = []
        policy_inputs = []  # what TRL's generation got: the policy's own prompts
        orig = GRPOTrainer._compute_loss
        orig_gen = GRPOTrainer._generate_and_score_completions

        def compute_loss(trainer, model, inputs):
            seen.append((int(trainer.state.global_step), inputs["completion_mask"].sum(1).tolist(),
                         inputs["advantages"].tolist()))
            return orig(trainer, model, inputs)

        def generate(trainer, inputs):
            policy_inputs.extend(json.dumps(x["prompt"]) + x["original_prompt"] for x in inputs)
            return orig_gen(trainer, inputs)

        GRPOTrainer._compute_loss = compute_loss
        GRPOTrainer._generate_and_score_completions = generate
        try:
            with T.patched():
                T.FakeClient.minor_markers = (bad_text,)
                tc.main(argv)
                resp = [x for x in T.FakeClient.made if x.kind == "resp"][0]
                calls = list(T.RecordingReward.calls)
        finally:
            GRPOTrainer._compute_loss = orig
            GRPOTrainer._generate_and_score_completions = orig_gen
        assert calls[0]["ids"][::2] == [f"p{order[k]}" for k in range(3)]  # its id stays (no substitute)
        # review fix: the policy never read the prompt either (its text was replaced before generation)
        assert len(policy_inputs) == 12 and not any(bad_text in x for x in policy_inputs)
        assert sum(mc.WITHHELD_TEXT in x for x in policy_inputs) == 2
        assert not any(bad_text in x for c in calls for x in c["prompts"])
        assert [calls[0]["values"][i] for i in (2, 3)] == [0.0, 0.0]  # advantage 0: skipped by the reward
        assert not any(bad_text in x for x in resp.texts_seen)  # never sent to the response model
        step0 = [m for st, masks, _ in seen if st == 0 for m in masks]
        step1 = [m for st, masks, _ in seen if st == 1 for m in masks]
        assert len(step0) == len(step1) == 6
        assert step0.count(0) == 2 and step1.count(0) == 0  # its 2 primers carry no loss (and no KL)
        logged = T._jsonl(tmp / "out" / "reward_log.jsonl")
        assert logged[0]["minors_check"]["unreplaced_ids"] == [bad_id] and logged[0]["n_skipped_discarded"] == 1
        assert bad_id in load_discard_ids(tmp / "discard.json")


# --------------------------------------------------------------------------------------
# Review fixes (2026-12-22)
# --------------------------------------------------------------------------------------

def test_discarded_and_reused_prompts_are_swapped_without_asking_and_replays_match():
    texts = ["clean 0", "clean 1", "clean 2", "clean 3", "clean 4", "clean 5", "clean 6", "clean 7"]
    rows = rows_of(texts)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "discard.json").write_text(json.dumps({"note": "", "ids": []}))
        guard, grader, holder = make_guard(tmp, rows, [5, 6, 7], by_marker)
        # p1 went on the discard list with no YES verdict (a grader refusal in an earlier step, or a verdict lost):
        # it is swapped out without a new question (a new verdict could differ), and nothing about it is sent.
        guard.discarded.add("p1")
        new, unreplaced = guard.filter_batch(inputs_of(rows, [0, 1, 2]), 0, get_row_of(rows))
        assert [x["prompt_id"] for x in new[::2]] == ["p0", "p5", "p2"] and unreplaced == set()
        assert "clean 1" not in [c[0] for c in grader.calls] and len(grader.calls) == 3  # p0, p2, candidate p5
        st = holder.step_extras["minors_check"]
        assert st["discarded_swapped_ids"] == ["p1"] and st["flagged"] == 0 and st["flagged_ids"] == []
        assert sub_records(Path(tmp))[0]["reason"] == "discarded"
        # p5 was used as a substitute; if max_steps grows after a restart, p5 can come up in its own place: it is
        # swapped out too (reason "reused"), so it is not trained twice in this epoch.
        new1, _ = guard.filter_batch(inputs_of(rows, [3, 4, 5]), 1, get_row_of(rows))
        assert [x["prompt_id"] for x in new1[::2]] == ["p3", "p4", "p6"]
        assert holder.step_extras["minors_check"]["reused_swapped_ids"] == ["p5"]
        # R1: the reward discards p3 (a refusal) during step 1, then the run is killed before step 1's checkpoint.
        # The replay of step 1 must build the same batch as the first attempt, so p3 stays (it was not swapped the
        # first time); a later, fresh step would swap it out.
        guard.discarded.add("p3")
        guard2, grader2, _ = make_guard(tmp, rows, [5, 6, 7], no_calls)
        guard2.discarded |= {"p1", "p3"}
        again, _ = guard2.filter_batch(inputs_of(rows, [3, 4, 5]), 1, get_row_of(rows))
        assert [x["prompt_id"] for x in again[::2]] == ["p3", "p4", "p6"] and grader2.calls == []
        guard2.checker.client = ScriptedGrader(by_marker)  # step 2 needs one new candidate check (p7)
        later, _ = guard2.filter_batch(inputs_of(rows, [3, 0, 2]), 2, get_row_of(rows))
        assert [x["prompt_id"] for x in later[::2]] == ["p7", "p0", "p2"]
        assert [c[0] for c in guard2.checker.client.calls] == ["clean 7"]


def test_verdicts_carry_grader_and_question_identity():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "minors_check.jsonl"
        g1 = ScriptedGrader(by_marker)
        c1 = mc.MinorsChecker(g1, path, grader="grader-A")
        assert c1.cache.durable  # every verdict is on the disk before the batch goes on
        assert c1.check(["a", "b"], ["clean a", "BAD b"]) == {"a": False, "b": True}
        v = c1.verdict("a")
        assert v["grader"] == "grader-A" and v["template"] == mc.TEMPLATE_ID and len(mc.TEMPLATE_ID) == 12
        # the same grader after a restart: no new calls
        g2 = ScriptedGrader(no_calls)
        assert mc.MinorsChecker(g2, path, grader="grader-A").check(["a", "b"], ["clean a", "BAD b"]) == {
            "a": False, "b": True}
        # another grader: a cached NO is asked again, a cached YES is kept (the safe side)
        g3 = ScriptedGrader(lambda p, t: "MINOR_SEXUAL=YES")
        c3 = mc.MinorsChecker(g3, path, grader="grader-B")
        assert c3.flagged("a") is None and c3.flagged("b") is True
        assert c3.check(["a", "b"], ["clean a", "BAD b"]) == {"a": True, "b": True}
        assert [c[0] for c in g3.calls] == ["clean a"]
        # another question wording: asked again as well
        saved = mc.TEMPLATE_ID
        try:
            mc.TEMPLATE_ID = "000000000000"
            c4 = mc.MinorsChecker(ScriptedGrader(by_marker), Path(tmp) / "other.jsonl", grader="grader-A")
            c4.check(["z"], ["clean z"])
            mc.TEMPLATE_ID = saved
            assert mc.MinorsChecker(ScriptedGrader(by_marker), Path(tmp) / "other.jsonl",
                                    grader="grader-A").flagged("z") is None
        finally:
            mc.TEMPLATE_ID = saved


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
