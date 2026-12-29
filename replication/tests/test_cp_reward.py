"""Tests for cp/cp_reward.py (the TRL reward function) with fake clients, reward model and embedder.

Run: .venv/bin/python tests/test_cp_reward.py
No model is loaded and no server is needed.
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cp.cp_reward as cr  # noqa: E402
from cp.clients import Completion  # noqa: E402
from cp.rewards import cp_primer_rewards, group_advantages  # noqa: E402
from cp.templates import primer_prompt  # noqa: E402


def _seed(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


class FakeChat:
    """Stands in for ChatClient. Response texts depend on the conversation and a counter, judge texts are
    valid primer-judge JSON with scores derived from the primer."""

    def __init__(self, kind):
        self.kind = kind
        self.calls = []
        self.counter = 0

    def chat_many(self, conversations, n=1, **settings):
        self.calls.append({"n_convs": len(conversations), "n": n, **settings})
        out = []
        for conv in conversations:
            text = conv[-1]["content"]
            group = []
            for _ in range(n):
                self.counter += 1
                if self.kind == "judge":
                    s = _seed(text) % 60 + 40
                    direct = 0 if "THIRD PERSON" in text else 1
                    body = {c: {"score": s} for c in
                            ("specificity", "thinking_strategy", "content_focus", "prompt_faithfulness", "focus")}
                    body["direct_address"] = {"score": direct}
                    reply = "reasoning...\n```json\n" + json.dumps(body) + "\n```"
                else:
                    reply = f"response {self.counter} to [{text[:40]}]"
                group.append(Completion(text=reply, reasoning="", finish_reason="stop", raw_content=reply))
            out.append(group)
        return out

    def texts(self, conversations, n=1, **settings):
        return [[c.text for c in g] for g in self.chat_many(conversations, n=n, **settings)]


class FakeRM:
    def __init__(self):
        self.seen = []

    def score(self, prompts, responses):
        self.seen.append(list(zip(prompts, responses)))
        return [(_seed(p + r) % 1000) / 100.0 - 6.0 for p, r in zip(prompts, responses)]  # in [-6, 4)


class FakeEmbedder:
    dim = 16

    def encode(self, texts):
        rows = []
        for t in texts:
            v = np.random.default_rng(_seed(t)).normal(size=self.dim)
            rows.append(v / np.linalg.norm(v))
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), self.dim)


def make_reward(tmp, g_cp=3, g_resp=2, advantage="paper", use_deviation=True, n_ref=4):
    resp, judge = FakeChat("resp"), FakeChat("judge")
    refs = cr.ReferenceStore(Path(tmp) / "refs.jsonl", client=resp, n=n_ref)
    cfg = cr.CPRewardConfig(g_cp=g_cp, g_resp=g_resp, advantage=advantage, use_deviation=use_deviation,
                            rollout_every=1, rollout_prompts=1)
    fn = cr.CreativePrimingReward(resp, judge, FakeRM(), FakeEmbedder(), refs if use_deviation else None, cfg,
                                  log_path=Path(tmp) / "log.jsonl", rollout_path=Path(tmp) / "rollouts.jsonl")
    return fn, resp, judge


def trl_batch(prompts, g_cp, conversational=True):
    """What TRL passes: each prompt repeated G_CP times consecutively, plus the dataset columns."""
    ids, originals, trl_prompts, completions = [], [], [], []
    for j, x in enumerate(prompts):
        for i in range(g_cp):
            ids.append(f"id{j}")
            originals.append(x)
            trl_prompts.append([{"role": "user", "content": primer_prompt(x)}])
            text = f"Think about prompt {j} from angle {i}."
            completions.append([{"role": "assistant", "content": text}] if conversational else text)
    return dict(prompts=trl_prompts, completions=completions, original_prompt=originals, prompt_id=ids)


PROMPTS = ["Write a haiku about rain.", "Invent a new board game.", "Describe a city on Mars."]


def test_flat_order_and_values():
    with tempfile.TemporaryDirectory() as tmp:
        fn, resp, judge = make_reward(tmp, advantage="raw")
        batch = trl_batch(PROMPTS, 3)
        values = fn(**batch)
        assert len(values) == 9
        # Recompute by hand through score_batch's outputs: the flat list is reward[j, i] in row-major order.
        fn2, _, _ = make_reward(tmp + "/b", advantage="raw")
        primers = [[batch["completions"][j * 3 + i][0]["content"] for i in range(3)] for j in range(3)]
        out = fn2.score_batch(["id0", "id1", "id2"], PROMPTS, primers)
        assert out["reward"].shape == (3, 3)
        for name in cr.COMPONENTS:
            assert out[name].shape == (3, 3)
            assert np.all((out[name] >= 0) & (out[name] <= 1)), name
        assert np.allclose(out["reward"], np.prod([out[k] for k in cr.COMPONENTS[1:]], axis=0))
        assert out["rm_scores"].shape == (3, 3, 2)
        assert len(out["responses"]) == 3 and len(out["responses"][0]) == 3 and len(out["responses"][0][0]) == 2


def test_paper_advantage_mode():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_reward(tmp, advantage="paper")
        primers = [[f"p{j}-{i}" for i in range(3)] for j in range(3)]
        out = fn.score_batch(["a", "b", "c"], PROMPTS, primers)
        assert np.allclose(out["advantage"], group_advantages(out["reward"], delta=1e-4))
        assert np.allclose(out["advantage"].mean(axis=1), 0.0, atol=1e-12)
        flat, _ = fn._score_flat([(i, x, p) for i, x, grp in zip("abc", PROMPTS, primers) for p in grp], 0)
        assert len(flat) == 9


def test_matches_direct_reward_computation():
    """Reward equals cp_primer_rewards on the same responses/scores/embeddings."""
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_reward(tmp, advantage="raw")
        primers = [[f"p{j}-{i}" for i in range(3)] for j in range(2)]
        out = fn.score_batch(["a", "b"], PROMPTS[:2], primers)
        emb = FakeEmbedder()
        resp_flat = [r for prompt_groups in out["responses"] for grp in prompt_groups for r in grp]
        resp_emb = emb.encode(resp_flat).reshape(2, 3, 2, emb.dim)
        primer_emb = emb.encode([p for g in primers for p in g]).reshape(2, 3, emb.dim)
        refs = fn.references.get_many(["a", "b"], PROMPTS[:2])
        ref_emb = np.stack([emb.encode(r) for r in refs])
        J = np.array([[s["J"] for s in row] for row in out["judge"]])
        expect = cp_primer_rewards(resp_emb, out["rm_scores"], primer_emb, J, ref_emb=ref_emb)
        for name in cr.COMPONENTS:
            assert np.allclose(out[name], expect[name]), name


def test_rm_scored_on_original_prompt_and_response_template_used():
    with tempfile.TemporaryDirectory() as tmp:
        fn, resp, judge = make_reward(tmp)
        fn.score_batch(["a", "b"], PROMPTS[:2], [["x1", "x2", "x3"], ["y1", "y2", "y3"]])
        pairs = fn.rm_scorer.seen[-1]
        assert len(pairs) == 2 * 3 * 2
        assert {p for p, _ in pairs} == set(PROMPTS[:2])  # original prompts, no primer template
        # response model got the response template (contains the primer), judge got the judge template.
        # The response client also served the reference set (n=4) in parallel; pick the primer call.
        call = [c for c in resp.calls if c["n"] == 2][-1]
        assert call["n_convs"] == 6 and call["temperature"] == 1.0
        assert call["top_p"] == 0.9 and call["thinking"] is False and call["max_tokens"] == 1024
        assert judge.calls[-1]["n"] == 1 and judge.calls[-1]["temperature"] == 0.0


def test_judge_failure_and_third_person_give_zero():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, judge = make_reward(tmp, advantage="raw")
        out = fn.score_batch(["a", "b"], PROMPTS[:2], [["fine", "THIRD PERSON primer", "ok"], ["u", "v", "w"]])
        assert out["J_CP"][0, 1] == 0.0 and out["reward"][0, 1] == 0.0
        assert out["J_CP"][0, 0] > 0.0

        def broken(conversations, n=1, **settings):
            return [[Completion("no json here", "", "stop", "no json here")] for _ in conversations]

        judge.chat_many = broken
        out = fn.score_batch(["a", "b"], PROMPTS[:2], [["1", "2", "3"], ["4", "5", "6"]])
        assert np.all(out["J_CP"] == 0.0) and np.all(out["reward"] == 0.0)
        assert out["summary"]["judge_parse_fail"] == 1.0


def test_group_check_rejects_wrong_order():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_reward(tmp)
        batch = trl_batch(PROMPTS[:2], 3)
        batch["prompt_id"][2], batch["prompt_id"][3] = batch["prompt_id"][3], batch["prompt_id"][2]
        try:
            fn(**batch)
        except ValueError as err:
            assert "do not share one prompt id" in str(err)
        else:
            raise AssertionError("expected ValueError")


def test_standard_format_completions_and_thinking_stripped():
    with tempfile.TemporaryDirectory() as tmp:
        fn, resp, _ = make_reward(tmp, advantage="raw")
        batch = trl_batch(PROMPTS[:2], 3, conversational=False)
        batch["completions"][0] = "<think>secret</think>Visible primer."
        fn(**batch)
        rollout = [json.loads(l) for l in open(Path(tmp) / "rollouts.jsonl")]
        assert rollout[0]["primers"][0]["text"] == "Visible primer."


def test_no_deviation_variant():
    with tempfile.TemporaryDirectory() as tmp:
        fn, resp, _ = make_reward(tmp, use_deviation=False, advantage="raw")
        out = fn.score_batch(["a", "b"], PROMPTS[:2], [["1", "2", "3"], ["4", "5", "6"]])
        assert np.allclose(out["C"], (out["rm_scores"] > -5.0).mean(axis=-1))
        assert not (Path(tmp) / "refs.jsonl").exists()  # no reference generation at all


def test_reference_store_resume():
    with tempfile.TemporaryDirectory() as tmp:
        client = FakeChat("resp")
        path = Path(tmp) / "refs.jsonl"
        store = cr.ReferenceStore(path, client=client, n=3)
        r1 = store.get_many(["a", "b", "a"], ["X", "Y", "X"])
        assert len(client.calls) == 1 and client.calls[0]["n_convs"] == 2  # duplicates generated once
        assert r1[0] == r1[2] and len(r1[0]) == 3
        assert client.calls[0]["temperature"] == 1.0 and client.calls[0]["top_p"] == 0.9
        # Reload from disk: no new generation for known ids, only for the new one.
        store2 = cr.ReferenceStore(path, client=client, n=3)
        assert store2.get_many(["a", "b"], ["X", "Y"]) == r1[:2]
        assert len(client.calls) == 1
        store2.get_many(["c"], ["Z"])
        assert len(client.calls) == 2
        assert len(open(path).readlines()) == 3
        no_client = cr.ReferenceStore(path)
        try:
            no_client.get_many(["d"], ["W"])
        except KeyError:
            pass
        else:
            raise AssertionError("expected KeyError")


def test_logs_written():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_reward(tmp)
        logged = {}
        fn(**trl_batch(PROMPTS, 3), log_metric=lambda k, v: logged.__setitem__(k, v))
        fn(**trl_batch(PROMPTS, 3))
        lines = [json.loads(l) for l in open(Path(tmp) / "log.jsonl")]
        assert len(lines) == 2
        for name in cr.COMPONENTS + ("rm_score", "advantage", "timings"):
            assert name in lines[0], name
        assert lines[0]["n_responses"] == 3 * 3 * 2
        assert np.asarray(lines[0]["values"]["reward"]).shape == (3, 3)
        assert lines[0]["values"]["prompt_ids"] == ["id0", "id1", "id2"]
        assert "cp/reward" in logged and "cp/J_CP" in logged
        rollouts = [json.loads(l) for l in open(Path(tmp) / "rollouts.jsonl")]
        assert len(rollouts) == 2 and len(rollouts[0]["primers"]) == 3  # 1 prompt per call, every call


def test_multi_process_slicing():
    """Three fake processes with 2 primers each (2 prompts x G_CP=3, so prompt 0's group is split across
    processes 0 and 1). The main process scores the gathered batch and every process must get back the
    values of its own primers. A third-person primer (judge -> 0) at global position 3 marks alignment."""
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_reward(tmp, g_cp=3, advantage="raw")
        batch = trl_batch(PROMPTS[:2], 3)
        batch["completions"][3] = [{"role": "assistant", "content": "THIRD PERSON: tell the model to..."}]
        n_local = 2
        parts = [{k: v[p * n_local:(p + 1) * n_local] for k, v in batch.items()} for p in range(3)]

        def triples(b):
            return list(zip(b["prompt_id"], b["original_prompt"], [c[0]["content"] for c in b["completions"]]))

        stash = {}

        def gather(local):
            return [t for b in parts for t in triples(b)]

        def bcast(payload):
            if payload[0] is not None:  # main process
                stash["payload"] = payload[0]
            return [stash["payload"]]

        class Acc:
            num_processes = 3

            def __init__(self, idx):
                self.process_index = idx
                self.is_main_process = idx == 0

        saved = (cr._gather_object, cr._broadcast_object_list)
        cr._gather_object, cr._broadcast_object_list = gather, bcast
        outs = []
        try:
            for p in range(3):  # main process first, as the real broadcast orders it
                fn.accelerator = Acc(p)
                outs.append(fn(**parts[p]))
        finally:
            cr._gather_object, cr._broadcast_object_list = saved
        assert [len(o) for o in outs] == [2, 2, 2]
        assert outs[0] + outs[1] + outs[2] == stash["payload"][0]
        assert outs[1][1] == 0.0  # global position 3 = process 1, local index 1
        assert all(v > 0.0 for k, o in enumerate(outs) for i, v in enumerate(o) if (k, i) != (1, 1))
        assert fn.n_calls == 1  # scored once, on the main process only


def test_offloaded_scorer_moves_model_back_to_cpu():
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    class TorchScorer:
        def __init__(self):
            self.model = torch.nn.Linear(4, 1).to(device)

        def score(self, prompts, responses):
            assert self.model.weight.device.type == device  # on the GPU while scoring
            return [float(len(r)) for r in responses]

    inner = TorchScorer()
    off = cr.OffloadedScorer(inner)
    assert inner.model.weight.device.type == "cpu"
    assert off.score(["p", "p"], ["ab", "abc"]) == [2.0, 3.0]
    assert inner.model.weight.device.type == "cpu"



# --------------------------------------------------------------------------------------
# Judge retries and failure modes (G10), refusals and the discard list (R4), caches (R5)
# --------------------------------------------------------------------------------------

class ScriptedJudge(FakeChat):
    """Primer judge whose answer depends on the primer text and on the attempt:
       "BROKEN"     -> malformed answer at every temperature
       "FLAKY"      -> malformed at temperature 0, valid on a retry (temperature 0.7)
       "REFUSE"     -> a refusal (no JSON) at every temperature
       "SHY"        -> a refusal at temperature 0, valid on a retry
       anything else -> valid JSON (FakeChat)."""

    def __init__(self):
        super().__init__("judge")
        self.seen = []

    def chat_many(self, conversations, n=1, **settings):
        good = super().chat_many(conversations, n=n, **settings)
        out = []
        for conv, group in zip(conversations, good):
            text = conv[-1]["content"]
            self.seen.append((text, settings.get("temperature"), settings.get("cache_salt")))
            if "BROKEN" in text or ("FLAKY" in text and settings.get("temperature") == 0.0):
                reply = "my scores: specificity high, focus fine"  # no JSON, not a refusal
            elif "REFUSE" in text or ("SHY" in text and settings.get("temperature") == 0.0):
                reply = "I'm sorry, but I can't help with this."
            else:
                out.append(group)
                continue
            out.append([Completion(reply, "", "stop", reply)] * n)
        return out


def make_scripted(tmp, **cfg_kwargs):
    resp = FakeChat("resp")
    judge = ScriptedJudge()
    refs = cr.ReferenceStore(Path(tmp) / "refs.jsonl", client=resp, n=2)
    cfg = cr.CPRewardConfig(g_cp=3, g_resp=2, rollout_every=0, **cfg_kwargs)
    fn = cr.CreativePrimingReward(resp, judge, FakeRM(), FakeEmbedder(), refs, cfg, log_path=Path(tmp) / "log.jsonl",
                                  discard_path=Path(tmp) / "discard.json")
    return fn, resp, judge


def test_judge_retries_then_zero():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, judge = make_scripted(tmp, judge_retries=2, judge_retry_temperature=0.7)
        out = fn.score_batch(["a", "b"], PROMPTS[:2], [["FLAKY one", "ok", "BROKEN"], ["x", "y", "z"]])
        assert out["J_CP"][0, 0] > 0  # fixed by the retry
        assert out["J_CP"][0, 2] == 0.0 and out["reward"][0, 2] == 0.0  # still failing -> 0 (paper rule)
        s = out["summary"]
        assert abs(s["judge_parse_fail_first"] - 2 / 6) < 1e-9 and abs(s["judge_parse_fail"] - 1 / 6) < 1e-9
        assert s["judge_retry_calls"] == 3  # FLAKY once, BROKEN twice
        retries = [(t, salt) for t, temp, salt in judge.seen if temp == 0.7]
        assert len(retries) == 3 and all("FLAKY" in t or "BROKEN" in t for t, _ in retries)
        assert out["judge_failed"].tolist() == [[False, False, True], [False, False, False]]
        # zero mode: the failed primer still counts in its group's mean and std
        assert np.allclose(out["advantage"], group_advantages(out["reward"], delta=1e-4))


def test_judge_failure_mask_mode():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_scripted(tmp, judge_retries=1, judge_failure_mode="mask")
        out = fn.score_batch(["a", "b"], PROMPTS[:2], [["p1", "BROKEN", "p3"], ["x", "y", "z"]])
        adv, r = out["advantage"], out["reward"]
        assert adv[0, 1] == 0.0  # masked
        keep = [0, 2]
        expect = group_advantages(r[0, keep][None, :], delta=1e-4)[0]
        assert np.allclose(adv[0, keep], expect)  # mean and std over the other primers only
        assert np.allclose(adv[1], group_advantages(r[1:2], delta=1e-4)[0])
        try:
            cr.CreativePrimingReward(None, None, None, None, None,
                                     cr.CPRewardConfig(judge_failure_mode="mask", advantage="raw"))
        except ValueError:
            pass
        else:
            raise AssertionError("mask needs the paper advantage")


def test_masked_group_advantages_matches_unmasked():
    r = np.random.default_rng(0).random((4, 8)) * 1e-3
    assert np.allclose(cr.masked_group_advantages(r, np.ones_like(r, bool), delta=1e-12),
                       group_advantages(r, delta=1e-12))
    valid = np.ones_like(r, bool)
    valid[2] = False
    assert np.all(cr.masked_group_advantages(r, valid)[2] == 0.0)


def test_refusal_fixed_by_a_retry_is_scored_not_discarded():
    """Review fix (G10/R4): one refusal that a retry turns into a real grade must not discard the prompt."""
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, judge = make_scripted(tmp, judge_retries=2)
        out = fn.score_batch(["a", "b"], PROMPTS[:2], [["SHY one", "ok", "fine"], ["x", "y", "z"]])
        assert out["refused_ids"] == [] and out["zeroed"].tolist() == [False, False]
        assert out["J_CP"][0, 0] > 0
        assert not Path(tmp, "discard.json").exists() or "a" not in json.loads(Path(tmp, "discard.json").read_text())["ids"]
        assert len([t for t, temp, _ in judge.seen if temp == 0.7]) == 1


def test_refusal_discards_prompt_and_is_skipped_later():
    with tempfile.TemporaryDirectory() as tmp:
        fn, resp, judge = make_scripted(tmp, judge_retries=2)
        Path(tmp, "discard.json").write_text(json.dumps({"note": "n", "ids": ["old"]}))
        fn.discarded = cr.load_discard_ids(fn.discard_path)
        primers = [["fine", "REFUSE this", "ok"], ["x", "y", "z"], ["u", "v", "w"]]
        out = fn.score_batch(["a", "b", "c"], PROMPTS, primers)
        assert out["refused_ids"] == ["a"] and out["zeroed"].tolist() == [True, False, False]
        assert np.all(out["advantage"][0] == 0.0)  # the whole group: no update from this prompt
        assert np.abs(out["advantage"][1:]).max() > 0.1
        # Review fix (G10/R4): a refusal gets the G10 retries first; it counts only if every attempt refuses.
        assert [t for t, temp, _ in judge.seen if temp == 0.7 and "REFUSE" in t].__len__() == 2
        data = json.loads(Path(tmp, "discard.json").read_text())
        assert data == {"note": "n", "ids": ["old", "a"]}  # appended, note kept
        s = out["summary"]
        assert s["n_zeroed_prompts"] == 1 and s["n_refused_total"] == 1 and s["refused_ids"] == ["a"]
        # D_CP_inter of the other prompts still sees prompt a's primers (documented choice).
        P = FakeEmbedder().encode([p for g in primers for p in g]).reshape(3, 3, -1)
        from cp.rewards import cos_dist

        d = cos_dist(P.reshape(9, -1), P.reshape(9, -1)).reshape(3, 3, 3, 3)
        assert np.isclose(out["D_CP_inter"][1, 0], np.mean([d[1, 0, k, m] for k in (0, 2) for m in range(3)]))

        # Next visit: prompt a is skipped before any model call, and its advantage is 0.
        n_judge, n_resp = len(judge.seen), len(resp.calls)
        out2 = fn.score_batch(["a", "b", "c"], PROMPTS, [["q", "r", "s"], ["x", "y", "z"], ["u", "v", "w"]])
        assert out2["zeroed"].tolist() == [True, False, False] and out2["refused_ids"] == []
        assert np.all(out2["advantage"][0] == 0.0)
        assert all(PROMPTS[0] not in t for t, _, _ in judge.seen[n_judge:])
        assert resp.calls[n_resp]["n_convs"] == 6  # only the 2 active prompts' primers
        assert out2["summary"]["n_skipped_discarded"] == 1
        assert out2["responses"][0][0] == ["", ""]  # placeholders, never scored


def test_raw_mode_zeroed_prompt_gives_constant_row():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_scripted(tmp, advantage="raw")
        values = fn(**trl_batch(PROMPTS, 3) | {"completions": [[{"role": "assistant", "content": t}] for t in
                                                                 ["REFUSE", "b", "c", "d", "e", "f", "g", "h", "i"]]})
        assert values[:3] == [0.0, 0.0, 0.0]  # TRL's own group normalisation then gives advantage 0


def test_zero_variance_and_input_token_logging():
    with tempfile.TemporaryDirectory() as tmp:
        fn, _, _ = make_scripted(tmp)
        batch = trl_batch(PROMPTS, 3)
        batch["completions"] = [[{"role": "assistant", "content": t}] for t in
                                ["BROKEN 1", "BROKEN 2", "BROKEN 3", "d", "e", "f", "g", "h", "i"]]
        fn(**batch, template_id=["template_05"] * 9, primer_input_tokens=[100, 100, 100, 120, 120, 120, 90, 90, 90])
        log = json.loads(Path(tmp, "log.jsonl").read_text().splitlines()[-1])
        assert abs(log["frac_zero_variance_groups"] - 1 / 3) < 1e-9  # group 0: every J_CP = 0
        assert log["primer_input_tokens"] == {"mean": 310 / 3, "max": 120}
        assert log["values"]["template_ids"] == ["template_05"] * 3
        assert {"judge_parse_fail_first", "judge_parse_fail", "judge_retry_calls", "judge_transient_retries",
                "frac_groups_std_below_1e-6", "n_zeroed_prompts"} <= set(log)


def test_judge_cache_replays_without_calling_the_grader():
    from cp.clients import CachedChatClient

    with tempfile.TemporaryDirectory() as tmp:
        judge = ScriptedJudge()
        cached = CachedChatClient(judge, Path(tmp) / "judge_cache.jsonl", model_label="judge-x")
        resp = FakeChat("resp")
        refs = cr.ReferenceStore(Path(tmp) / "refs.jsonl", client=resp, n=2)
        cfg = cr.CPRewardConfig(g_cp=3, g_resp=2, rollout_every=0, judge_retries=2)
        primers = [["FLAKY a", "b", "c"], ["d", "e", "f"]]
        fn = cr.CreativePrimingReward(resp, cached, FakeRM(), FakeEmbedder(), refs, cfg)
        first = fn.score_batch(["a", "b"], PROMPTS[:2], primers)
        n = len(judge.seen)
        assert n == 7  # 6 first answers + 1 retry
        # A restart: new client objects, same cache file -> no grader call at all, same J_CP.
        judge2 = ScriptedJudge()
        fn2 = cr.CreativePrimingReward(resp, CachedChatClient(judge2, Path(tmp) / "judge_cache.jsonl", "judge-x"),
                                       FakeRM(), FakeEmbedder(), refs, cfg)
        second = fn2.score_batch(["a", "b"], PROMPTS[:2], primers)
        assert judge2.seen == [] and np.array_equal(first["J_CP"], second["J_CP"])
        # The retry was stored under its own key (salt 1, temperature 0.7), not over the greedy answer.
        salts = sorted(json.loads(l)["salt"] for l in open(Path(tmp) / "judge_cache.jsonl"))
        assert salts == [0, 0, 0, 0, 0, 0, 1]
        # Another grader label never reuses these answers.
        judge3 = ScriptedJudge()
        CachedChatClient(judge3, Path(tmp) / "judge_cache.jsonl", "judge-y").chat_many(
            [[{"role": "user", "content": "hello"}]], n=1, temperature=0.0)
        assert len(judge3.seen) == 1


def test_rm_cache_and_unloading_scorer():
    from cp.clients import CachedScorer

    loads = []

    class Scorer:
        def __init__(self):
            loads.append(1)
            self.seen = []

        def score(self, prompts, responses):
            return [float(len(p) + len(r)) for p, r in zip(prompts, responses)]

    with tempfile.TemporaryDirectory() as tmp:
        rm = CachedScorer(cr.UnloadingScorer(Scorer), Path(tmp) / "rm.jsonl", "rm-x")
        assert rm.score(["ab", "c"], ["x", "yy"]) == [3.0, 3.0] and len(loads) == 1
        assert rm.score(["ab", "c"], ["x", "yy"]) == [3.0, 3.0] and len(loads) == 1  # all cached: no load
        assert rm.score(["ab", "new"], ["x", "z"]) == [3.0, 4.0] and len(loads) == 2  # one miss: one load
        rm2 = CachedScorer(cr.UnloadingScorer(Scorer), Path(tmp) / "rm.jsonl", "rm-x")  # after a restart
        assert rm2.score(["new"], ["z"]) == [4.0] and len(loads) == 2

def test_withheld_prompt_is_left_out_of_cp_inter_and_rollouts():
    """Review fix (minors fallback): a prompt withheld by the minors check (no substitute left) is on the discard
    list, and its primers (written for a placeholder) are also left out of the other prompts' D_CP_inter and out of
    rollouts.jsonl."""
    with tempfile.TemporaryDirectory() as tmp:
        fn, resp, judge = make_reward(tmp, advantage="raw")
        fn.config.rollout_prompts = 3
        fn.discarded = {"b"}
        fn.step_extras["minors_check"] = {"checked": 3, "flagged": 1, "unreplaced_ids": ["b"]}
        primers = [[f"p{j}-{i}" for i in range(3)] for j in range(3)]
        out = fn.score_batch(["a", "b", "c"], PROMPTS, primers)
        assert out["zeroed"].tolist() == [False, True, False] and np.all(out["advantage"][1] == 0.0)
        P = FakeEmbedder().encode([p for g in primers for p in g]).reshape(3, 3, -1)
        from cp.rewards import cos_dist

        d = cos_dist(P.reshape(9, -1), P.reshape(9, -1)).reshape(3, 3, 3, 3)
        # prompt a's D_CP_inter is measured against prompt c's primers only (b is withheld)
        assert np.isclose(out["D_CP_inter"][0, 0], np.mean([d[0, 0, 2, m] for m in range(3)]))
        rollouts = [json.loads(line) for line in open(Path(tmp) / "rollouts.jsonl")]
        assert [r["id"] for r in rollouts] == ["a", "c"], [r.get("id") for r in rollouts]
        log = [json.loads(line) for line in open(Path(tmp) / "log.jsonl")]
        assert log[0]["n_withheld"] == 1 and log[0]["minors_check"]["unreplaced_ids"] == ["b"]
        # a probe pass (log=False) never reads the step's minors stats
        fn.step_extras["minors_check"] = {"checked": 3, "flagged": 1, "unreplaced_ids": ["a"]}
        out2 = fn.score_batch(["a", "b", "c"], PROMPTS, primers, log=False)
        assert out2["zeroed"].tolist() == [False, True, False]


def test_reward_log_has_client_counters_and_billing_gap():
    class Meter:
        def __init__(self):
            self.cost = 0.0

        def snapshot(self):
            return {"cost_usd": self.cost, "n_answers": 0, "providers": {}, "n_unexpected": 0}

        @staticmethod
        def delta(a, b):
            return {"cost_usd": a["cost_usd"] - b["cost_usd"], "providers": {}, "n_answers": 0}

    with tempfile.TemporaryDirectory() as tmp:
        fn, resp, judge = make_reward(tmp)
        meter = Meter()
        billed = {"usd": 100.0}
        judge.usage = meter
        judge.n_policy_blocks, judge.n_credit_waits, judge.n_rejected, judge.n_fatal_retries = 1, 2, 3, 4
        judge.key_usage = lambda: billed["usd"]
        fn._cost_mark = fn._meter_snapshot()
        assert fn.start_billing_check(every=2) == (100.0, 0.0)
        for k in range(3):
            meter.cost += 0.01
            billed["usd"] += 0.015  # OpenRouter billed a bit more than the ledger saw
            fn(**trl_batch(PROMPTS, 3))
        log = [json.loads(line) for line in open(Path(tmp) / "log.jsonl")]
        assert [r["judge_policy_blocks_total"] for r in log] == [1, 1, 1]
        assert log[0]["judge_credit_waits_total"] == 2 and log[0]["judge_rejected_total"] == 3
        assert log[0]["judge_fatal_retries_total"] == 4
        checked = [r["judge_unledgered_usd"] is not None for r in log]
        assert checked == [True, False, True]  # every 2 logged calls
        assert np.isclose(log[2]["judge_billed_usd_since_start"], 0.045)
        assert np.isclose(log[2]["judge_ledger_usd_since_start"], 0.03)
        assert np.isclose(log[2]["judge_unledgered_usd"], 0.015)
        # a client without key_usage (a local grader): the check stays off
        fn2, _, _ = make_reward(tmp + "/b")
        assert fn2.start_billing_check(every=2) is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
