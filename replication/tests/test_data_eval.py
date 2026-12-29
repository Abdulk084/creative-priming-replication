"""Tests for cp/data.py, scripts/prep_data.py (overlap check, discards), scripts/make_reference.py
(pause-safe resume), scripts/eval_noveltybench.py (primer settings, judge failures = 0, outage waits)
and the batch arithmetic and config parsing of scripts/train_cp.py. Synthetic inputs and fake clients
only (random embeddings, fake scores, no servers, no models).

Run: .venv/bin/python tests/test_data_eval.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cp import data  # noqa: E402
from cp import discard  # noqa: E402
import cp.clients  # noqa: E402
import scripts.eval_noveltybench as ev  # noqa: E402
import scripts.make_reference as mr  # noqa: E402
import scripts.prep_data as prep  # noqa: E402
import scripts.train_cp as tc  # noqa: E402


def _df(rows):
    return pd.DataFrame([{
        "conversation_id": f"c{i}",
        "messages": m,
        "is_well_formed": wf,
        "filter_open_ended": a, "filter_complexity": b, "filter_creative_potential": c,
        "filter_score": a + b + c,
    } for i, (m, wf, a, b, c) in enumerate(rows)])


def test_filter_threshold_and_well_formed():
    msgs = [{"role": "user", "content": "x"}]
    df = _df([
        (msgs, True, 2, 2, 2),   # 6: kept (boundary)
        (msgs, True, 3, 2, 0),   # 5: dropped
        (msgs, False, 3, 3, 3),  # 9 but malformed: dropped
        (msgs, True, 3, 3, 3),   # 9: kept
        (msgs, True, 0, 3, 3),   # 6 with a zero axis: kept (the filter is on the sum)
    ])
    kept = data.filter_creative(df)
    assert list(kept["conversation_id"]) == ["c0", "c3", "c4"]
    assert len(data.filter_creative(df, require_well_formed=False)) == 4


def test_first_user_turn_and_rows():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first"},
            {"role": "assistant", "content": "a"}, {"role": "user", "content": "second"}]
    assert data.first_user_turn(msgs) == "first"
    rows = data.training_rows(_df([(msgs, True, 2, 2, 2)]))
    assert rows[0]["prompt"] == "first" and rows[0]["n_turns"] == 4 and rows[0]["filter_score"] == 6
    try:
        data.first_user_turn([{"role": "assistant", "content": "a"}])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_noveltybench_rows():
    comps = {"components": [{"name": "A", "description": "d", "scoring_ranges": {}},
                            {"name": "B", "description": "d", "scoring_ranges": {}}]}
    df = pd.DataFrame([{"id": "curated-0", "prompt": "p", "prompt_specific_components": json.dumps(comps),
                        "judge_prompt_template": "... {{RESPONSE}} ..."}])
    row = data.noveltybench_rows(df)[0]
    assert row["n_components"] == 2 and row["component_names"] == ["A", "B"]


def test_jsonl_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [{"id": "a", "prompt": "{braces} and ünïcode"}, {"id": "b", "prompt": "x"}]
        data.write_jsonl(Path(tmp) / "x.jsonl", rows)
        assert data.read_jsonl(Path(tmp) / "x.jsonl") == rows
        assert data.load_eval_prompts(Path(tmp) / "x.jsonl", ids=["b"]) == [rows[1]]


def _fake_run(run_dir, ids, n, rng, quality_fn, emb_fn):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "emb").mkdir(exist_ok=True)
    for pid in ids:
        ev.append(run_dir / "judge.jsonl", {"id": pid, "quality": quality_fn(pid), "parsed": [], "raw": []})
        np.save(run_dir / "emb" / f"{pid}.npy", emb_fn(pid))
        ev.append(run_dir / "clusters.jsonl", {"id": pid, "labels": [int(x) for x in rng.integers(0, 3, size=n)]})


def test_metrics_stage_with_reference_and_failed_judgments():
    rng = np.random.default_rng(0)
    n, D = 8, 32
    ids = ["p0", "p1"]
    prompts = [{"id": pid} for pid in ids]
    ref_emb = {pid: rng.normal(size=(n, D)) for pid in ids}
    with tempfile.TemporaryDirectory() as tmp:
        ref_dir, run_dir = Path(tmp) / "direct", Path(tmp) / "method"
        # p1's reference has one failed judgment: with G20h it counts as 0 in the threshold too.
        ref_q = {"p0": [80.0] * n, "p1": [80.0] * (n - 1) + [None]}
        _fake_run(ref_dir, ids, n, rng, lambda pid: ref_q[pid], lambda pid: ref_emb[pid])
        q = {"p0": [90.0] * (n - 1) + [None], "p1": [70.0] * n}  # None = judge still failing after retries
        _fake_run(run_dir, ids, n, rng, lambda pid: q[pid], lambda pid: rng.normal(size=(n, D)))

        args = ev.parse_args(["--method", "primer", "--run_dir", str(run_dir), "--reference_run", str(ref_dir)])
        assert args.judge_failure_mode == "zero"  # G20h default
        summary = ev.stage_metrics(args, prompts, run_dir, ref_dir)
        rows = [json.loads(l) for l in open(run_dir / "metrics_per_prompt.jsonl")]
        assert summary["n_prompts"] == 2
        assert rows[0]["quality"] == 90.0 * (n - 1) / n and rows[0]["judge_failures"] == 1  # failure = 0
        assert rows[0]["quality_failures_left_out"] == 90.0
        assert rows[0]["quality_threshold"] == 80.0
        assert rows[1]["quality_threshold"] == 80.0 * (n - 1) / n  # reference failure = 0 as well
        assert rows[1]["ref_judge_failures"] == 1
        assert rows[0]["n_creative"] <= n - 1  # the failed-judge response never passes the filter
        assert rows[1]["n_creative"] == 0  # quality 70 < threshold 70
        jf = summary["judge_failures"]
        assert jf["mode"] == "zero" and jf["responses_failed"] == 1 and jf["responses_total"] == 2 * n
        assert jf["reference_responses_failed"] == 1
        assert abs(jf["quality_mean_failures_left_out"] - 80.0) < 1e-9  # (90 + 70) / 2
        assert abs(summary["metrics"]["quality"]["mean"] - (90.0 * 7 / 8 + 70.0) / 2) < 1e-9
        assert "quality_failures_left_out" not in summary["metrics"]

        # The old NoveltyBench convention is still available: failures left out of both means.
        args = ev.parse_args(["--method", "primer", "--run_dir", str(run_dir), "--reference_run", str(ref_dir),
                              "--judge_failure_mode", "leave_out"])
        ev.stage_metrics(args, prompts, run_dir, ref_dir)
        rows = [json.loads(l) for l in open(run_dir / "metrics_per_prompt.jsonl")]
        assert rows[0]["quality"] == 90.0 and rows[1]["quality_threshold"] == 80.0
        for _, key, _ in ev.TABLE1:
            assert key in summary["metrics"], key
        assert (run_dir / "table1.md").exists()

        # The reference scored against itself: deviation 0 and every deviation-derived metric 0.
        args = ev.parse_args(["--method", "direct", "--run_dir", str(ref_dir)])
        s = ev.stage_metrics(args, prompts, ref_dir, ref_dir)["metrics"]
        assert s["deviation"]["mean"] == 0.0 and s["filtered_vendi"]["mean"] == 0.0
        assert s["auc_dev_vendi"]["mean"] == 0.0 and s["vus_distinct"]["mean"] == 0.0


def test_metrics_stage_skips_incomplete_prompts():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        ref_dir, run_dir = Path(tmp) / "direct", Path(tmp) / "m"
        _fake_run(ref_dir, ["a", "b"], 4, rng, lambda pid: [50.0] * 4, lambda pid: rng.normal(size=(4, 8)))
        _fake_run(run_dir, ["a"], 4, rng, lambda pid: [60.0] * 4, lambda pid: rng.normal(size=(4, 8)))
        args = ev.parse_args(["--method", "primer", "--run_dir", str(run_dir), "--reference_run", str(ref_dir),
                              "--no_sweeps"])
        summary = ev.stage_metrics(args, [{"id": "a"}, {"id": "b"}], run_dir, ref_dir)
        assert summary["n_prompts"] == 1


def test_train_batch_layout_and_config():
    args = tc.parse_args(["--prompts_per_step", "8", "--g_cp", "8", "--micro_batch", "8"])
    assert tc.batch_layout(args, 1) == (8, 8)  # 64 primers per step = 8 micro-batches of 8
    assert tc.batch_layout(args, 2) == (8, 4)
    for bad in (["--prompts_per_step", "1"], ["--micro_batch", "6"]):
        try:
            tc.batch_layout(tc.parse_args(bad), 1)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"expected SystemExit for {bad}")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "c.yaml"
        cfg.write_text("prompts_per_step: 4\nuse_deviation: false\nT: -3.5\n")
        a = tc.parse_args(["--config", str(cfg), "--prompts_per_step", "6"])
        assert a.prompts_per_step == 6 and a.use_deviation is False and a.T == -3.5  # flag beats YAML
        cfg.write_text("not_a_setting: 1\n")
        try:
            tc.parse_args(["--config", str(cfg)])
        except SystemExit:
            pass
        else:
            raise AssertionError("expected SystemExit for an unknown YAML key")
    a = tc.parse_args(["--no_lora", "--T", "-5.5"])
    assert a.lora is False and a.T == -5.5


def test_shipped_configs_parse():
    for name in ("cp_small.yaml", "cp_paper.yaml"):
        a = tc.parse_args(["--config", str(ROOT / "configs" / name)])
        assert a.g_cp == 8 and a.g_resp == 8 and a.T == -5.0 and a.learning_rate == 1e-6


def test_audit_fixes_precision_and_top_k():
    # Full fine-tune (paper config) must keep fp32 master weights; vLLM response sampling must switch off
    # Qwen3's top_k=20. The Mac LoRA config sends no top_k (mlx_lm.server rejects -1, its default is off).
    paper = tc.parse_args(["--config", str(ROOT / "configs" / "cp_paper.yaml")])
    assert paper.lora is False and paper.dtype == "float32" and paper.bf16_mixed_precision is True
    assert paper.response_top_k == -1
    small = tc.parse_args(["--config", str(ROOT / "configs" / "cp_small.yaml")])
    assert small.lora is True and small.response_top_k is None
    assert tc.parse_args(["--response_top_k", "-1"]).response_top_k == -1
    e = ev.parse_args(["--method", "primer", "--run_dir", "x", "--primer_top_k", "-1"])
    # G20b: primer top-k is now always sent; 0 = off by default.
    assert e.primer_top_k == -1 and ev.parse_args(["--method", "direct", "--run_dir", "x"]).primer_top_k == 0


# --------------------------------------------------------------------------------------
# Discarded prompts (owner rule R4)
# --------------------------------------------------------------------------------------

def _write_discard(path, ids):
    path.write_text(json.dumps({"note": "test", "ids": ids}))


def test_load_train_prompts_skips_discarded():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = [{"id": f"t{i}", "prompt": f"p{i}"} for i in range(5)]
        data.write_jsonl(tmp / "train.jsonl", rows)
        dpath = tmp / "discard_ids.json"
        _write_discard(dpath, ["t1", "t3"])
        got = data.load_train_prompts(tmp / "train.jsonl", discard_path=dpath)
        assert [r["id"] for r in got] == ["t0", "t2", "t4"]
        # limit applies after the discards are removed
        assert [r["id"] for r in data.load_train_prompts(tmp / "train.jsonl", limit=2, discard_path=dpath)] \
            == ["t0", "t2"]
        assert len(data.load_train_prompts(tmp / "train.jsonl", skip_discarded=False, discard_path=dpath)) == 5
        # an id added during training (grader refusal) is skipped on the next load (restart / epoch 2)
        discard.append_discard_ids(ids=["t4"], path=dpath)  # keywords: works with either argument order
        assert [r["id"] for r in data.load_train_prompts(tmp / "train.jsonl", discard_path=dpath)] == ["t0", "t2"]
        doc = json.loads(dpath.read_text())
        assert doc["note"] == "test" and sorted(doc["ids"]) == ["t1", "t3", "t4"]
        kept, dropped = data.drop_discarded(rows, dpath)
        assert dropped == ["t1", "t3", "t4"] and len(kept) == 2


def test_real_discard_file_ids_not_in_prepared_training_file():
    # The shipped discard file must hold its ids and none may be loaded for training.
    # (The owner cut the list from 5 ids to 1 on 2026-12-22: adult content is no longer discarded.)
    ids = discard.load_discard_ids(discard.DISCARD_FILE)
    assert len(ids) >= 1
    if data.TRAIN_JSONL.exists():
        loaded = {r["id"] for r in data.load_train_prompts()}
        assert not (loaded & ids)


# --------------------------------------------------------------------------------------
# Train/eval overlap check (G20m)
# --------------------------------------------------------------------------------------

def test_normalisation():
    assert data.normalize_prompt("  Tell   ME\ta\nJoke ") == "tell me a joke"
    assert data.normalize_prompt("ＴＥＬＬ") == "tell"  # NFKC folds full-width letters
    assert data.normalize_loose("Name a colour!!") == "name a colour"


def test_find_overlap_exact_near_and_contains():
    eval_rows = [{"id": "e0", "prompt": "Tell me a joke"},
                 {"id": "e1", "prompt": "Name a color"},
                 {"id": "e2", "prompt": "Write a short story about a lighthouse keeper"}]
    train_rows = [
        {"id": "x_exact", "prompt": "  tell ME a   joke"},        # exact after case/space normalisation
        {"id": "x_near", "prompt": "Name a colour!"},              # one-letter + punctuation change
        {"id": "x_task", "prompt": "Tell me a story"},             # different task, same opening
        {"id": "x_contains", "prompt": "Write a short story about a lighthouse keeper. Make it sad and "
                                       "set it in 1890."},       # contains e2: reported, not dropped
        {"id": "x_far", "prompt": "Explain how volcanoes form"},
        {"id": "x_miss", "prompt": "Write a short story about a lighthouse ghost"},  # ratio 0.876: listed only
    ]
    ov = data.find_overlap(train_rows, eval_rows)
    assert ov["exact"] == [{"train_id": "x_exact", "eval_id": "e0"}]
    assert [(m["train_id"], m["eval_id"]) for m in ov["near"]] == [("x_near", "e1")]
    assert ov["near"][0]["ratio"] >= data.NEAR_DUP_RATIO
    assert ov["drop_ids"] == ["x_exact", "x_near"]
    assert ov["contains"] == [{"train_id": "x_contains", "eval_id": "e2"}]
    assert [(m["train_id"], m["eval_id"], m["words"], m["words_changed"]) for m in ov["near_misses"]] \
        == [("x_miss", "e2", [8, 8], 1)]
    assert data.NEAR_MISS_RATIO <= ov["near_misses"][0]["ratio"] < data.NEAR_DUP_RATIO
    assert ov["closest"][0]["train_id"] == "x_near"  # closest is sorted, highest first
    assert all("prompt" not in m for m in ov["near"] + ov["exact"] + ov["closest"])  # ids only, no texts


def test_find_overlap_length_band_does_not_miss_matches():
    # Brute force over random edits: the length pre-filter must never skip a pair whose ratio >= 0.9.
    import difflib
    import random

    rnd = random.Random(0)
    words = "the a write poem story about sea cat moon tell me joke list five ideas name".split()
    eval_rows = [{"id": f"e{i}", "prompt": " ".join(rnd.choice(words) for _ in range(rnd.randint(2, 8)))}
                 for i in range(15)]
    train_rows = []
    for i in range(300):
        base = rnd.choice(eval_rows)["prompt"]
        chars = list(base)
        for _ in range(rnd.randint(0, 4)):
            pos = rnd.randrange(len(chars))
            chars[pos:pos + rnd.randint(0, 2)] = rnd.choice(["", "x", "yz"])
        train_rows.append({"id": f"t{i}", "prompt": "".join(chars)})
    ov = data.find_overlap(train_rows, eval_rows)
    got = {(m["train_id"], m["eval_id"]) for m in ov["near"]}
    want = set()
    for t in train_rows:
        for e in eval_rows:
            if data.normalize_prompt(t["prompt"]) == data.normalize_prompt(e["prompt"]):
                continue
            a, b = data.normalize_loose(t["prompt"]), data.normalize_loose(e["prompt"])
            if a and b and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= data.NEAR_DUP_RATIO:
                want.add((t["id"], e["id"]))
    assert got == want and len(want) > 0


def test_embedding_overlap_and_prep_overlap_step():
    eval_emb = np.eye(3, dtype=np.float32)
    v = np.array([0.99, 0.141, 0.0], dtype=np.float32)
    v /= np.linalg.norm(v)
    train_emb = np.stack([v, np.array([0.6, 0.8, 0.0], dtype=np.float32)])
    hits, best = data.embedding_overlap(["a", "b"], train_emb, ["e0", "e1", "e2"], eval_emb, threshold=0.95)
    assert [(h["train_id"], h["eval_id"]) for h in hits] == [("a", "e0")] and best > 0.95

    eval_rows = [{"id": "e0", "prompt": "Tell me a joke"}]
    rows = [{"id": "t0", "prompt": "tell me a joke"}, {"id": "t1", "prompt": "Explain tides"}]
    kept, rep = prep.overlap_step(rows, eval_rows)
    assert [r["id"] for r in kept] == ["t1"]
    assert rep["dropped_ids"] == ["t0"] and rep["dropped_count"] == 1 and rep["embedding"]["run"] is False


# --------------------------------------------------------------------------------------
# Pause-safe file helpers
# --------------------------------------------------------------------------------------

def test_repair_jsonl_torn_line_duplicates_and_bad_middle_line():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ref.jsonl"
        assert data.repair_jsonl(path)["rows"] == 0  # missing file is fine
        path.write_text('{"id": "a", "responses": [1]}\n{"id": "b", "responses": [2]}\n'
                        '{"id": "a", "responses": [9]}\n{"id": "c", "resp')
        rep = data.repair_jsonl(path)
        assert rep == {"rows": 2, "torn_last_line": True, "duplicates_dropped": 1, "rewritten": True}
        rows = data.read_jsonl(path)
        assert rows == [{"id": "a", "responses": [1]}, {"id": "b", "responses": [2]}]  # first "a" kept
        assert data.repair_jsonl(path)["rewritten"] is False  # clean file is left alone
        path.write_text('{"id": "a"}\n{broken\n{"id": "b"}\n')
        try:
            data.repair_jsonl(path)
        except ValueError:
            pass
        else:
            raise AssertionError("a bad line in the middle must raise, not be dropped")


def test_atomic_write_leaves_no_temp_files():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.json"
        data.atomic_write_text(path, "one")
        os.chmod(path, 0o640)
        data.atomic_write_text(path, "two")
        assert path.read_text() == "two" and os.listdir(tmp) == ["x.json"]
        assert path.stat().st_mode & 0o777 == 0o640  # permissions of the old file are kept


def _outage():
    """The error ChatClient raises after its own retries during an outage (RuntimeError from the cause)."""
    try:
        raise ConnectionError("server down")
    except ConnectionError as err:
        try:
            raise RuntimeError("request failed after 6 attempts") from err
        except RuntimeError as wrapped:
            return wrapped


def test_wait_and_retry_backoff_and_error_classes():
    import openai

    assert data.is_transient_error(_outage())
    assert data.is_transient_error(TimeoutError())
    assert not data.is_transient_error(ValueError("bad request"))
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) <= 9:
            raise _outage()
        return "ok"

    out = data.wait_and_retry(flaky, what="test", sleep=sleeps.append, log=lambda m: None)
    assert out == "ok" and len(calls) == 10
    assert sleeps[:4] == [5.0, 10.0, 20.0, 40.0] and max(sleeps) == 600.0  # capped at 10 minutes

    def broken():
        raise ValueError("not an outage")

    try:
        data.wait_and_retry(broken, what="test", sleep=sleeps.append, log=lambda m: None)
    except ValueError:
        pass
    else:
        raise AssertionError("non-transient errors must be raised at once")
    # openai's own error classes count as transient too
    err = openai.APIConnectionError.__new__(openai.APIConnectionError)  # no request object needed
    assert data.is_transient_error(err)


# --------------------------------------------------------------------------------------
# make_reference.py: resumable and pause-safe
# --------------------------------------------------------------------------------------

class _FakeRefClient:
    """Stands in for ChatClient in ReferenceStore: texts(convs, n, **settings)."""

    def __init__(self, fail_on_call=None, outages=0):
        self.calls = 0
        self.fail_on_call = fail_on_call  # raise KeyboardInterrupt on this call (simulated kill)
        self.outages = outages  # first `outages` calls fail as a server outage
        self.prompts_seen = []

    def wait_until_ready(self):
        return None

    def texts(self, convs, n=1, **settings):
        self.calls += 1
        if self.outages > 0:
            self.outages -= 1
            raise _outage()
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise KeyboardInterrupt
        self.prompts_seen.extend(c[-1]["content"] for c in convs)
        return [[f"r{j}:{c[-1]['content'][:5]}" for j in range(n)] for c in convs]


def _ref_args(tmp, extra=(), allow=True):
    return mr.parse_args(["--out", str(tmp / "ref.jsonl"), "--train_file", str(tmp / "train.jsonl"),
                          "--discard_file", str(tmp / "discard.json"), "--n", "3", "--chunk", "2",
                          *(["--allow_unchecked_prompts"] if allow else []), *extra])


def test_make_reference_minors_rule():
    # Owner minors rule: by default nothing is sent; with --minors_verdicts only cleared (NO) prompts are sent.
    from cp.clients import DiskCache

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data.write_jsonl(tmp / "train.jsonl", [{"id": f"t{i}", "prompt": f"prompt {i}"} for i in range(4)])
        _write_discard(tmp / "discard.json", [])
        quiet, nosleep = (lambda m: None), (lambda s: None)
        client = _FakeRefClient()
        try:
            mr.run(_ref_args(tmp, allow=False), client, log=quiet, sleep=nosleep)
        except SystemExit as err:
            assert "minors" in str(err)
        else:
            raise AssertionError("expected a refusal without --minors_verdicts or --allow_unchecked_prompts")
        assert client.calls == 0 and not (tmp / "ref.jsonl").exists()
        verdicts = DiskCache(tmp / "minors_check.jsonl")
        verdicts.put("t0", {"flag": False, "verdict": "NO", "attempts": ["NO"]})
        verdicts.put("t1", {"flag": True, "verdict": "YES", "attempts": ["YES"]})
        verdicts.put("t3", {"flag": False, "verdict": "NO", "attempts": ["NO"]})
        args = _ref_args(tmp, ["--minors_verdicts", str(tmp / "minors_check.jsonl")], allow=False)
        assert mr.run(args, client, log=quiet, sleep=nosleep) == 2
        assert client.prompts_seen == ["prompt 0", "prompt 3"]  # t1 flagged, t2 never checked


def test_make_reference_resume_no_duplicates_no_loss():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = [{"id": f"t{i}", "prompt": f"prompt {i}"} for i in range(7)]
        data.write_jsonl(tmp / "train.jsonl", rows)
        _write_discard(tmp / "discard.json", ["t6"])
        quiet = lambda m: None  # noqa: E731
        nosleep = lambda s: None  # noqa: E731
        args = _ref_args(tmp)
        assert args.top_k == 0 and args.min_p == 0.0  # G20a: sent explicitly as off

        # Run 1: an outage on the first call (waited out), then killed during the 3rd batch.
        client = _FakeRefClient(fail_on_call=4, outages=1)
        try:
            mr.run(args, client, log=quiet, sleep=nosleep)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("expected the simulated kill")
        saved = data.read_jsonl(tmp / "ref.jsonl")
        assert [r["id"] for r in saved] == ["t0", "t1", "t2", "t3"]  # two full batches, nothing partial

        # A torn last line, as if the Mac lost power in the middle of an append.
        with open(tmp / "ref.jsonl", "a") as f:
            f.write('{"id": "t4", "prompt": "prompt 4", "respo')

        # Run 2: same command resumes with the next unseen prompts only.
        client = _FakeRefClient()
        assert mr.run(args, client, log=quiet, sleep=nosleep) == 2
        assert client.prompts_seen == ["prompt 4", "prompt 5"]
        saved = data.read_jsonl(tmp / "ref.jsonl")
        assert [r["id"] for r in saved] == ["t0", "t1", "t2", "t3", "t4", "t5"]  # t6 is discarded
        assert all(len(r["responses"]) == 3 for r in saved)

        # Run 3: nothing left to do, nothing re-generated.
        client = _FakeRefClient()
        assert mr.run(args, client, log=quiet, sleep=nosleep) == 0 and client.calls == 0

        # Different settings on the same file: refuse instead of mixing two kinds of references.
        try:
            mr.run(_ref_args(tmp, ["--top_p", "1.0"]), _FakeRefClient(), log=quiet, sleep=nosleep)
        except SystemExit as err:
            assert "top_p" in str(err)
        else:
            raise AssertionError("expected SystemExit for changed settings")

        # A second copy writing the same file at the same time is refused.
        fd = mr.acquire_lock(args.out)
        try:
            mr.run(args, _FakeRefClient(), log=quiet, sleep=nosleep)
        except SystemExit as err:
            assert "already writing" in str(err)
        else:
            raise AssertionError("expected SystemExit while another copy holds the lock")
        finally:
            os.close(fd)


# --------------------------------------------------------------------------------------
# eval_noveltybench.py: primer settings (G20b), template_01 (G11), judge retries (G20h, R3)
# --------------------------------------------------------------------------------------

def test_eval_primer_defaults_and_template_01():
    from cp.templates import primer_messages

    args = ev.parse_args(["--method", "primer", "--run_dir", "x", "--reference_run", "y"])
    assert ev.primer_sampling(args) == {"temperature": 1.0, "top_p": 1.0, "max_tokens": 512,
                                        "thinking": False, "top_k": 0}
    assert Path(args.primer_template).name == "template_01.txt"
    text, info = ev.load_primer_template(args.primer_template)
    assert info["is_published_template"] is True
    assert ev.eval_primer_messages(text, "a {brace} prompt") == primer_messages("a {brace} prompt")


class _FakeChatClient:
    """Stands in for cp.clients.ChatClient in the eval stages. reply(messages, settings) -> text."""

    instances = []

    def __init__(self, url, model, **kw):
        self.url, self.calls = url, []
        _FakeChatClient.instances.append(self)

    def wait_until_ready(self):
        return None

    def chat_many(self, convs, n=1, **settings):
        self.calls.append((convs, n, settings))
        out = []
        for c in convs:
            group = []
            for j in range(n):
                t = _FakeChatClient.reply(self, c, settings)
                group.append(cp.clients.Completion(text=t, reasoning="", finish_reason="stop", raw_content=t))
            out.append(group)
        return out

    def texts(self, convs, n=1, **settings):
        return [[c.text for c in g] for g in self.chat_many(convs, n=n, **settings)]


def _with_fake_client(fn):
    saved = cp.clients.ChatClient
    cp.clients.ChatClient = _FakeChatClient
    _FakeChatClient.instances = []
    try:
        return fn()
    finally:
        cp.clients.ChatClient = saved


def test_eval_gen_sends_g20b_primer_settings():
    def reply(client, conv, settings):
        return "PRIMER" if client.url == "primer" else "RESPONSE"

    _FakeChatClient.reply = reply
    with tempfile.TemporaryDirectory() as tmp:
        args = ev.parse_args(["--method", "primer", "--run_dir", tmp, "--reference_run", "y", "--n", "2",
                              "--primer_url", "primer", "--response_url", "response"])
        prompts = [{"id": "q0", "prompt": "Tell me a joke"}]
        _with_fake_client(lambda: ev.stage_gen(args, prompts, Path(tmp)))
        primer_client = [c for c in _FakeChatClient.instances if c.url == "primer"][0]
        convs, n, settings = primer_client.calls[0]
        assert n == 2 and settings == {"temperature": 1.0, "top_p": 1.0, "max_tokens": 512,
                                       "thinking": False, "top_k": 0}
        text, _ = ev.load_primer_template(ev.EVAL_PRIMER_TEMPLATE)
        assert convs[0] == ev.eval_primer_messages(text, "Tell me a joke")
        row = ev.read_cache(Path(tmp) / "generations.jsonl")["q0"]
        assert row["primers"] == ["PRIMER", "PRIMER"] and row["responses"] == ["RESPONSE", "RESPONSE"]


def test_eval_judge_retries_then_failure_and_empty_answers():
    # Response "good" -> parses at T 0. "flaky" -> unparseable at T 0, parses at T 0.7 (a retry fixes it).
    # "bad" -> never parses (stored as None, scored 0 by stage_metrics). "empty" -> empty answer once,
    # which is asked again (not counted as a parse failure), then parses.
    seen_empty = {"n": 0}

    def reply(client, conv, settings):
        r = conv[-1]["content"]
        if r == "empty":
            seen_empty["n"] += 1
            return "" if seen_empty["n"] == 1 else "50"
        if r == "good":
            return "80"
        if r == "flaky":
            return "60" if settings["temperature"] == 0.7 else "garbage"
        return "garbage"

    _FakeChatClient.reply = reply
    saved = (ev.parse_eval_judge, ev.eval_judge_prompt_from_row, ev.time.sleep)
    ev.parse_eval_judge = lambda t, n_components=None: ({"quality": float(t)} if t.strip().isdigit() else None)
    ev.eval_judge_prompt_from_row = lambda template, response: response
    ev.time.sleep = lambda s: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ev.append(run / "generations.jsonl", {"id": "q0", "responses": ["good", "flaky", "bad", "empty"]})
            args = ev.parse_args(["--method", "direct", "--run_dir", tmp])
            prompts = [{"id": "q0", "judge_prompt_template": "t", "n_components": 2}]
            _with_fake_client(lambda: ev.stage_judge(args, prompts, run))
            row = ev.read_cache(run / "judge.jsonl")["q0"]
            assert row["quality"] == [80.0, 60.0, None, 50.0]
            judge = _FakeChatClient.instances[0]
            temps = [c[2]["temperature"] for c in judge.calls]
            assert temps[0] == 0.0 and temps.count(0.7) == 2  # 2 retries at 0.7 (G20h), no more
            assert ev.quality_for_mean(row["quality"], "zero").tolist() == [80.0, 60.0, 0.0, 50.0]
    finally:
        ev.parse_eval_judge, ev.eval_judge_prompt_from_row, ev.time.sleep = saved


def test_eval_judge_waits_out_an_outage():
    state = {"down": 3}

    class Outage(_FakeChatClient):
        def chat_many(self, convs, n=1, **settings):
            if state["down"] > 0:
                state["down"] -= 1
                raise _outage()
            return super().chat_many(convs, n=n, **settings)

    _FakeChatClient.reply = lambda client, conv, settings: "70"
    import time as _time

    real_sleep = _time.sleep
    _time.sleep = lambda s: None  # wait_and_retry sleeps through the time module
    try:
        texts = ev.judge_texts(Outage("judge", "m"), [[{"role": "user", "content": "x"}]], 0.0, 16)
    finally:
        _time.sleep = real_sleep
    assert texts == ["70"] and state["down"] == 0  # waited, never turned into a failure



def test_eval_judge_identity_is_kept_and_a_change_stops_with_78():
    """Review fix: judge.jsonl had no judge identity, so a second invocation with another judge mixed two graders'
    grades in one run. run_dir/judge_identity.json keeps it; another judge stops with exit 78."""
    import contextlib
    import io

    _FakeChatClient.reply = lambda client, conv, settings: "70"
    saved = (ev.parse_eval_judge, ev.eval_judge_prompt_from_row)
    ev.parse_eval_judge = lambda t, n_components=None: ({"quality": float(t)} if t.strip().isdigit() else None)
    ev.eval_judge_prompt_from_row = lambda template, response: response
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ev.append(run / "generations.jsonl", {"id": "q0", "responses": ["a"]})
            ev.append(run / "generations.jsonl", {"id": "q1", "responses": ["b"]})
            prompts = [{"id": "q0", "judge_prompt_template": "t", "n_components": 1}]
            base = ["--method", "direct", "--run_dir", tmp, "--config", str(ROOT / "configs/eval_paper_judge.yaml"),
                    "--judge_api_key_file", "none"]
            args = ev.parse_args(base)
            _with_fake_client(lambda: ev.stage_judge(args, prompts, run))
            ident = json.loads((run / "judge_identity.json").read_text())["identity"]
            assert ident == {"judge_name": "qwen/qwen3-235b-a22b-2507@deepinfra/fp8",
                             "judge_model": "qwen/qwen3-235b-a22b-2507", "judge_provider": "deepinfra/fp8",
                             "judge_host": "openrouter.ai", "judge_temperature": 0.0, "judge_max_tokens": 4096}
            more = prompts + [{"id": "q1", "judge_prompt_template": "t", "n_components": 1}]
            other = ev.parse_args(base + ["--judge_provider", "parasail/fp8"])
            try:
                _with_fake_client(lambda: ev.stage_judge(other, more, run))
            except SystemExit as err:
                assert "judge_provider" in str(err) and "--allow_judge_change" in str(err)
            else:
                raise AssertionError("another eval judge in the same run dir must be refused")
            assert "q1" not in ev.read_cache(run / "judge.jsonl")  # nothing graded by the other judge
            err = io.StringIO()
            saved_load = ev.load_eval_prompts
            ev.load_eval_prompts = lambda *a, **k: more
            try:
                with contextlib.redirect_stderr(err):
                    code = _with_fake_client(lambda: ev.main(base + ["--judge_provider", "parasail/fp8",
                                                                     "--stages", "judge"]))
            finally:
                ev.load_eval_prompts = saved_load
            assert code == 78 and "FATAL (exit 78)" in err.getvalue() and "judge_provider" in err.getvalue()
            # the same judge goes on (main returns 0 on success); on purpose another judge is allowed
            allowed = ev.parse_args(base + ["--judge_provider", "parasail/fp8", "--allow_judge_change"])
            with contextlib.redirect_stdout(io.StringIO()):
                _with_fake_client(lambda: ev.stage_judge(allowed, more, run))
            assert "q1" in ev.read_cache(run / "judge.jsonl")
            assert json.loads((run / "judge_identity.json").read_text())["previous"] == ident
    finally:
        ev.parse_eval_judge, ev.eval_judge_prompt_from_row = saved


def test_eval_metrics_refuse_a_reference_graded_by_another_judge_and_main_returns_0():
    import contextlib
    import io

    rng = np.random.default_rng(2)
    n, D = 4, 8
    ids = ["p0"]
    with tempfile.TemporaryDirectory() as tmp:
        ref_dir, run_dir = Path(tmp) / "direct", Path(tmp) / "method"
        _fake_run(ref_dir, ids, n, rng, lambda pid: [80.0] * n, lambda pid: rng.normal(size=(n, D)))
        _fake_run(run_dir, ids, n, rng, lambda pid: [70.0] * n, lambda pid: rng.normal(size=(n, D)))
        a = {"judge_name": "j", "judge_model": "m", "judge_provider": "deepinfra/fp8", "judge_host": "openrouter.ai",
             "judge_temperature": 0.0, "judge_max_tokens": 4096}
        (ref_dir / "judge_identity.json").write_text(json.dumps({"identity": a}))
        (run_dir / "judge_identity.json").write_text(json.dumps({"identity": {**a, "judge_provider": "other"}}))
        args = ev.parse_args(["--method", "primer", "--run_dir", str(run_dir), "--reference_run", str(ref_dir)])
        try:
            ev.stage_metrics(args, [{"id": "p0"}], run_dir, ref_dir)
        except SystemExit as err:
            assert "different eval judges" in str(err)
        else:
            raise AssertionError("a Table 1 row graded by two judges must be refused")
        (run_dir / "judge_identity.json").write_text(json.dumps({"identity": a}))
        saved_load = ev.load_eval_prompts
        ev.load_eval_prompts = lambda *a, **k: [{"id": "p0"}]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                assert ev.main(["--method", "primer", "--run_dir", str(run_dir), "--reference_run", str(ref_dir),
                                "--stages", "metrics"]) == 0
        finally:
            ev.load_eval_prompts = saved_load


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
