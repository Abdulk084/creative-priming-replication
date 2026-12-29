"""Tests for the pause-safe resume of scripts/eval_noveltybench.py: a crash at any moment leaves files that the next
run repairs or redoes (a half-written cache line, a half-written embedding file, the summary written in one rename).

Run: .venv/bin/python tests/test_eval_resume.py
Fake clients and a fake embedder only (no model, no server, no GPU).
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cp.clients  # noqa: E402
import scripts.eval_noveltybench as ev  # noqa: E402


def test_repair_cache_keeps_complete_rows_and_cuts_a_torn_one():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "c.jsonl")
        assert ev.repair_cache(path) == "ok"  # no file yet
        ev.append(path, {"id": "a", "v": 1})
        ev.append(path, {"id": "b", "v": 2})
        good = path.read_bytes()
        assert ev.repair_cache(path) == "ok" and path.read_bytes() == good
        # a complete row whose newline was not written: only the newline is added
        with open(path, "ab") as f:
            f.write(json.dumps({"id": "c", "v": 3}).encode())
        assert ev.repair_cache(path) == "newline_added"
        assert set(ev.read_cache(path)) == {"a", "b", "c"} and path.read_bytes().endswith(b"\n")
        # half a row (killed while appending): cut off; the rows before it are byte-for-byte the same
        before = path.read_bytes()
        with open(path, "ab") as f:
            f.write(b'{"id": "d", "v": [1, 2')
        assert ev.repair_cache(path) == "torn_line_removed"
        assert path.read_bytes() == before
        ev.append(path, {"id": "d", "v": 4})  # the next append starts on a fresh line
        assert ev.read_cache(path)["d"]["v"] == 4
        assert not list(Path(tmp).glob(".*.tmp"))


def test_npy_files_are_written_atomically_and_checked():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp, "q.npy")
        assert not ev.npy_is_complete(p, 4)
        ev.save_npy_atomic(p, np.ones((4, 3), dtype=np.float32))
        assert ev.npy_is_complete(p, 4) and not ev.npy_is_complete(p, 5)
        assert not list(Path(tmp).glob(".*"))  # no temporary file left
        raw = p.read_bytes()
        p.write_bytes(raw[: len(raw) // 2])  # what an old non-atomic np.save could leave after a crash
        assert not ev.npy_is_complete(p, 4)
        p.write_bytes(b"not a numpy file")
        assert not ev.npy_is_complete(p, 4)
        np.save(p, np.ones(4))
        assert not ev.npy_is_complete(p, 4)  # 1-D: not an embedding matrix


class _FakeChat:
    calls = []

    def __init__(self, url, model, **kw):
        self.url = url

    def wait_until_ready(self):
        return None

    def chat_many(self, convs, n=1, **settings):
        _FakeChat.calls.append((self.url, len(convs), n))
        return [[cp.clients.Completion(text=f"{self.url}-{j}", reasoning="", finish_reason="stop",
                                       raw_content=f"{self.url}-{j}") for j in range(n)] for _ in convs]


def test_generation_resumes_after_a_torn_line():
    saved = cp.clients.ChatClient
    cp.clients.ChatClient = _FakeChat
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            args = ev.parse_args(["--method", "direct", "--run_dir", tmp, "--n", "2", "--response_url", "resp"])
            prompts = [{"id": "q0", "prompt": "one"}, {"id": "q1", "prompt": "two"}]
            _FakeChat.calls = []
            ev.stage_gen(args, prompts[:1], run)
            assert sum(c[1] for c in _FakeChat.calls) == 1
            with open(run / "generations.jsonl", "ab") as f:
                f.write(b'{"id": "q1", "responses": ["half')  # killed while appending q1
            _FakeChat.calls = []
            ev.stage_gen(args, prompts, run)
            assert sum(c[1] for c in _FakeChat.calls) == 1  # only q1 again; q0 kept
            rows = [json.loads(l) for l in (run / "generations.jsonl").read_text().splitlines()]
            assert [r["id"] for r in rows] == ["q0", "q1"] and rows[1]["responses"] == ["resp-0", "resp-1"]
    finally:
        cp.clients.ChatClient = saved


class _ConcurrencyChat(_FakeChat):
    made = []

    def __init__(self, url, model, concurrency=None, **kw):
        super().__init__(url, model, **kw)
        _ConcurrencyChat.made.append((url, concurrency))

    def texts(self, convs, n=1, **settings):
        return [[f"primer {j}" for j in range(n)] for _ in convs]


def test_response_concurrency_applies_to_the_response_server_only():
    """Review fix: --response_concurrency sets the requests in flight to the response server (a float32 trained
    model decodes 16 at a time); the primer server keeps --concurrency. Unset, both use --concurrency as before."""
    import contextlib
    import io

    saved = cp.clients.ChatClient
    cp.clients.ChatClient = _ConcurrencyChat
    try:
        template = ROOT / "gaps" / "primer_templates" / "template_01.txt"
        prompts = [{"id": "q0", "prompt": "one"}]
        for extra, want_resp in (([], 32), (["--response_concurrency", "16"], 16)):
            with tempfile.TemporaryDirectory() as tmp:
                args = ev.parse_args(["--method", "primer", "--run_dir", tmp, "--n", "2", "--response_url", "resp",
                                      "--primer_url", "prim", "--primer_template", str(template), "--concurrency",
                                      "32", *extra])
                _ConcurrencyChat.made = []
                ev.stage_gen(args, prompts, Path(tmp))
                assert dict(_ConcurrencyChat.made) == {"resp": want_resp, "prim": 32}, _ConcurrencyChat.made
        direct = ev.parse_args(["--method", "direct", "--run_dir", "x"])
        assert direct.response_concurrency is None and ev.response_concurrency(direct) == direct.concurrency == 16
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            assert ev.main(["--method", "direct", "--run_dir", tmp, "--response_concurrency", "0"]) == 78
    finally:
        cp.clients.ChatClient = saved


class _FakeEmbedder:
    encoded = []

    def __init__(self, model, batch_size=16):
        pass

    def encode(self, texts):
        _FakeEmbedder.encoded.append(len(texts))
        return np.ones((len(texts), 8), dtype=np.float32)


def test_embedding_redoes_a_half_written_file():
    saved_emb, saved_free = cp.clients.Embedder, ev._free
    cp.clients.Embedder = _FakeEmbedder
    ev._free = lambda obj: None  # the real one empties the MPS cache; these tests never touch the GPU
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for pid in ("q0", "q1"):
                ev.append(run / "generations.jsonl", {"id": pid, "responses": ["a", "b", "c"]})
            args = ev.parse_args(["--method", "direct", "--run_dir", tmp])
            prompts = [{"id": "q0"}, {"id": "q1"}]
            (run / "emb").mkdir()
            ev.save_npy_atomic(run / "emb" / "q0.npy", np.zeros((3, 8), dtype=np.float32))
            raw = (run / "emb" / "q0.npy").read_bytes()
            (run / "emb" / "q1.npy").write_bytes(raw[:40])  # cut off by a crash
            _FakeEmbedder.encoded = []
            ev.stage_embed(args, prompts, run)
            assert _FakeEmbedder.encoded == [3]  # q1 only
            assert ev.npy_is_complete(run / "emb" / "q1.npy", 3)
            assert np.load(run / "emb" / "q0.npy").sum() == 0  # q0 untouched
            _FakeEmbedder.encoded = []
            ev.stage_embed(args, prompts, run)
            assert _FakeEmbedder.encoded == []  # nothing left to do
    finally:
        cp.clients.Embedder, ev._free = saved_emb, saved_free


def test_metrics_repair_their_inputs_and_write_the_summary_in_one_rename():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        ref, run = Path(tmp, "direct"), Path(tmp, "m")
        for d, q in ((ref, 50.0), (run, 60.0)):
            (d / "emb").mkdir(parents=True)
            for pid in ("a", "b"):
                ev.append(d / "judge.jsonl", {"id": pid, "quality": [q] * 4, "parsed": [], "raw": []})
                ev.save_npy_atomic(d / "emb" / f"{pid}.npy", rng.normal(size=(4, 8)))
                ev.append(d / "clusters.jsonl", {"id": pid, "labels": [0, 1, 0, 2]})
        with open(run / "judge.jsonl", "ab") as f:
            f.write(b'{"id": "b", "quality": [6')  # a re-judge of b cut off by a crash
        args = ev.parse_args(["--method", "primer", "--run_dir", str(run), "--reference_run", str(ref),
                              "--no_sweeps"])
        summary = ev.stage_metrics(args, [{"id": "a"}, {"id": "b"}], run, ref)
        assert summary["n_prompts"] == 2
        assert json.loads((run / "summary.json").read_text())["n_prompts"] == 2
        assert (run / "table1.md").exists() and (run / "metrics_per_prompt.jsonl").exists()
        assert not list(run.glob(".*.tmp"))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
