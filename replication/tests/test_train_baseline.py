"""Tests for the DGRPO and DARLING baselines: cp/baseline_reward.py and scripts/train_baseline.py.

Run: .venv/bin/python tests/test_train_baseline.py            (all tests; exit code 1 if any fail)
     .venv/bin/python tests/test_train_baseline.py NAME ...   (only tests whose name contains NAME)

Everything runs on the CPU. Training uses the tiny RANDOM Qwen3 of tests/test_train_cp.py (only the cached
Qwen3-0.6B tokenizer is read) with the fake grader of test_train_cp.py and the fake reward model and embedder of
test_cp_reward.py; the DARLING classifier is a fake pair scorer, a tiny random ModernBERT, or (one test, on the
CPU) the real cached dogtooth/similarity-classifier-f168-hf. No server, no GPU, no paid API.

What is checked:
  1. Rewards on hand-computed examples: DGRPO Q * D (* Dev) and its (r - mean) / sqrt(var + delta) advantage;
     DARLING raw RM x max(D, 0.1) (* Dev) with its r - mean advantage; union-find (a ~ b, b ~ c joins a, b, c);
     the strict 0.32 threshold; DARLING's short-answer rule; negative RM scores kept; discarded prompts never
     scored and given advantage 0.
  2. The classifier input [CLS] a[:1022] [SEP] b[:1022] [SEP], batched = one by one, and the real classifier.
  3. Generation in calls of bounded size (the plan for Qwen3-1.7B, and the calls TRL really makes).
  4. Two-step tiny runs of both methods: TRL's advantages equal the returned ones, the policy reads the plain
     prompt, loss / advantage / KL settings reach TRL, logs, exports, TRAINING_DONE; deviation; probe passes.
  5. Kill-and-resume equivalence with a REAL SIGKILL: same prompts, responses, rewards and final LoRA weights as
     an uninterrupted run; the cut-off step's log line moved away; one checkpoint kept.
  6. The minors check: asked before each step generates, a flagged prompt replaced and never seen by the policy
     or the reward model; with no substitute left the row is withheld (placeholder text, loss masked).
  7. Fatal setup errors exit 78 (minors check off, config typo, bad method, bad flag, grader change, missing
     data_composition_from, a rejected grader key).
  8. The configs: dgrpo_small_lora.yaml and darling_small_lora.yaml against gaps/chosen_config.json and the CP
     fallback config, both built up to GRPOConfig and trained tiny; cp_small_lora_nodev.yaml differs from the
     fallback only in use_deviation, merge_at_end (after training only) and output_dir.
"""

import contextlib
import io
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
THIS = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # every model and tokenizer used here is in the local cache
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cp.baseline_reward as br  # noqa: E402
import cp.clients as clients  # noqa: E402
import scripts.train_baseline as tb  # noqa: E402
import scripts.train_cp as tc  # noqa: E402
import test_train_cp as T  # noqa: E402
from test_cp_reward import FakeEmbedder, FakeRM, _seed  # noqa: E402

PY = sys.executable


# --------------------------------------------------------------------------------------
# Fakes and helpers
# --------------------------------------------------------------------------------------

class FakePairScorer:
    """Stands in for ModernBertPairScorer: P(similar) depends only on the two texts (symmetric), so a step replayed
    after a restart sees the same partitions."""

    def __init__(self, *a, **k):
        self.n_pairs = 0

    def __call__(self, a, b):
        self.n_pairs += 1
        return (_seed("\x00".join(sorted([a, b]))) % 1000) / 1000.0

    def many(self, pairs, batch_size=8):
        return [self(a, b) for a, b in pairs]


class TablePairScorer:
    """P(similar) from a table keyed by the (unordered) pair; unknown pairs get `default`."""

    def __init__(self, table, default=0.0):
        self.table = {frozenset(k): v for k, v in table.items()}
        self.default = default
        self.asked = []

    def __call__(self, a, b):
        self.asked.append((a, b))
        return self.table.get(frozenset((a, b)), self.default)


class TableRM:
    def __init__(self, table):
        self.table = table
        self.seen = []

    def score(self, prompts, responses):
        self.seen += list(responses)
        return [self.table[r] for r in responses]


class TableEmbedder:
    def __init__(self, table):
        self.table = {k: np.asarray(v, dtype=np.float32) / np.linalg.norm(v) for k, v in table.items()}
        self.dim = len(next(iter(table.values())))
        self.seen = []

    def encode(self, texts):
        self.seen += list(texts)
        return np.stack([self.table[t] for t in texts]).astype(np.float32)


class RecordingBaseline(br.BaselineReward):
    calls = []
    crash_at_call = None

    def __call__(self, prompts, completions, **kwargs):
        values = super().__call__(prompts, completions, **kwargs)
        RecordingBaseline.calls.append({
            "ids": [str(x) for x in kwargs["prompt_id"]],
            "responses": [br.completion_text(c) for c in completions],
            "values": [float(v) for v in values],
            "prompts": [json.dumps(p) for p in prompts],
            "originals": list(kwargs["original_prompt"]),
            "step": int(kwargs["trainer_state"].global_step),
        })
        if RecordingBaseline.crash_at_call is not None and len(RecordingBaseline.calls) >= RecordingBaseline.crash_at_call:
            RecordingBaseline.crash_at_call = None
            raise T.Crash(f"injected crash after reward call {len(RecordingBaseline.calls)}")
        return values


class patched_bl:
    """Swap the servers, scorers and reward class that train_baseline.main() builds, and record what TRL got."""

    def __init__(self, stop_at_trainer=False, rm=None):
        self.stop_at_trainer = stop_at_trainer
        self.rm = rm
        self.captured = {"advantages": [], "inputs": [], "trainer": None, "config": None}

    def __enter__(self):
        from trl import GRPOTrainer

        self.saved = (clients.ChatClient, clients.RewardModelScorer, clients.Embedder, clients.read_api_key,
                      br.BaselineReward, br.ModernBertPairScorer, GRPOTrainer._generate_and_score_completions,
                      GRPOTrainer.__init__)
        clients.ChatClient = T.FakeClient
        clients.read_api_key = T._test_read_api_key
        T.FakeClient.minor_markers, T.FakeClient.refuse_marker, T.FakeClient.made = (), None, []
        rm = self.rm
        clients.RewardModelScorer = (lambda *a, **k: rm) if rm is not None else (lambda *a, **k: FakeRM())
        clients.Embedder = lambda *a, **k: FakeEmbedder()
        br.BaselineReward = RecordingBaseline
        br.ModernBertPairScorer = FakePairScorer
        RecordingBaseline.calls, RecordingBaseline.crash_at_call = [], None
        captured, orig_gen, orig_init = self.captured, GRPOTrainer._generate_and_score_completions, GRPOTrainer.__init__

        def gen(trainer, inputs):
            captured["inputs"].append([dict(x) for x in inputs])  # what the policy is asked (after the minors check)
            out = orig_gen(trainer, inputs)
            captured["trainer"] = trainer
            captured["advantages"].append(out["advantages"].detach().float().cpu().numpy().copy())
            return out

        class Stop(Exception):
            pass

        def init(trainer, *a, **k):
            captured["config"] = k["args"]
            if self.stop_at_trainer:
                raise Stop()
            orig_init(trainer, *a, **k)

        self.Stop = Stop
        GRPOTrainer._generate_and_score_completions = gen
        GRPOTrainer.__init__ = init
        return self

    def __exit__(self, *exc):
        from trl import GRPOTrainer

        (clients.ChatClient, clients.RewardModelScorer, clients.Embedder, clients.read_api_key, br.BaselineReward,
         br.ModernBertPairScorer, GRPOTrainer._generate_and_score_completions, GRPOTrainer.__init__) = self.saved
        return exc[0] is not None and exc[0] is self.Stop


def tiny_argv(tmp, method="dgrpo", extra=(), out="out"):
    """Command line for the tiny random model on the CPU (6 prompts, B = 3, G = 2, at most 4 sequences per
    generate call, so every step makes calls of 4 and 2)."""
    tmp = Path(tmp)
    if not (tmp / "tiny").exists():
        T.make_tiny_model(tmp / "tiny")
    if not (tmp / "train.jsonl").exists():
        T.write_prompts(tmp / "train.jsonl")
    return ["--method", method, "--policy_model", str(tmp / "tiny"), "--train_file", str(tmp / "train.jsonl"),
            "--reference_file", str(tmp / "ref.jsonl"), "--output_dir", str(tmp / out),
            "--prompts_per_step", "3", "--g", "2", "--micro_batch", "2", "--max_steps", "2",
            "--resp_max_tokens", "8", "--save_steps", "1000", "--rollout_every", "0", "--no_rm_offload",
            "--dtype", "float32", "--learning_rate", "1e-3", "--use_cpu", "--gen_batch_size", "4",
            "--discard_file", str(tmp / "discard.json"), "--judge_name", "fake-judge", *extra]


def _jsonl(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def _write_prompts(path, n):
    with open(path, "w") as f:
        for j in range(n):
            f.write(json.dumps({"id": f"q{j}", "prompt": f"Write something new, number {j}."}) + "\n")


def _write_refs(path, rows):
    with open(path, "w") as f:
        for pid, responses in rows.items():
            f.write(json.dumps({"id": pid, "prompt": "x", "responses": responses}) + "\n")


def _composition(path, train_file, train_ids, probe_ids):
    comp = {"train_file": str(train_file), "limit_prompts": None, "discard_file": "x", "n_in_file": 0,
            "n_discarded_at_start": 0, "seed": 0, "probe_ids": list(probe_ids), "train_ids": list(train_ids),
            "created": "test"}
    Path(path).write_text(json.dumps(comp))
    return comp


def _expect_78(argv, needle, patch=True, **kw):
    err = io.StringIO()
    ctx = patched_bl(stop_at_trainer=True, **kw) if patch else contextlib.nullcontext()
    with ctx, contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        code = tb.main(argv)
    assert code == 78, (code, argv, err.getvalue()[-2000:])
    assert "FATAL (exit 78)" in err.getvalue() and needle in err.getvalue(), err.getvalue()[-2000:]


# --------------------------------------------------------------------------------------
# 1. Rewards on hand-computed examples
# --------------------------------------------------------------------------------------

def test_union_find_joins_chains_and_labels_in_order():
    eq = np.zeros((5, 5), dtype=bool)
    eq[0, 1] = eq[1, 2] = True  # a ~ b and b ~ c, but not a ~ c: one partition {a, b, c}
    eq[3, 4] = True
    assert br.union_find_labels(eq).tolist() == [0, 0, 0, 1, 1]
    assert br.union_find_labels(np.zeros((3, 3), bool)).tolist() == [0, 1, 2]
    eq = np.zeros((4, 4), dtype=bool)
    eq[2, 3] = eq[0, 3] = True  # joined through the last element
    assert br.union_find_labels(eq).tolist() == [0, 1, 0, 0]
    # NoveltyBench's greedy rule (cp.metrics) would keep c apart from a; union-find does not.
    long = ["alpha one two three four five six", "beta one two three four five six",
            "gamma one two three four five six"]
    scorer = TablePairScorer({(long[0], long[1]): 0.9, (long[1], long[2]): 0.9, (long[0], long[2]): 0.1})
    labels, n = br.darling_partition(long, scorer)
    assert labels.tolist() == [0, 0, 0] and n == 3
    from cp.metrics import partition_responses

    assert partition_responses(long, scorer, threshold=0.32) == [0, 0, 1]


def test_darling_partition_threshold_and_short_answer_rule():
    a, b = "the first long answer with seven words", "the second long answer with seven words"
    assert br.darling_partition([a, b], TablePairScorer({(a, b): 0.32}))[0].tolist() == [0, 1]  # strict >
    assert br.darling_partition([a, b], TablePairScorer({(a, b): 0.3201}))[0].tolist() == [0, 0]
    # Both at most 5 words: decided by shared words (2 * |shared| >= longer length), the classifier is not asked.
    short = ["yes", "Yes indeed", "no", "maybe so"]
    scorer = TablePairScorer({}, default=1.0)
    labels, n = br.darling_partition(short, scorer)
    assert labels.tolist() == [0, 0, 1, 2] and n == 0 and scorer.asked == []
    # One short and one long answer: the classifier decides, head first (earlier response first, as DARLING).
    scorer = TablePairScorer({}, default=0.0)
    br.darling_partition(["yes", a], scorer)
    assert scorer.asked == [("yes", a)]


def test_darling_reward_hand_computed():
    labels = np.array([[0, 0, 1, 2], [0, 0, 0, 0]])
    rm = np.array([[2.0, -1.0, 3.0, 0.5], [2.0, -1.0, 3.0, 0.5]])
    out = br.darling_parts(labels, rm)
    assert np.allclose(out["D_raw"], [[2 / 3, 2 / 3, 1, 1], [0, 0, 0, 0]])
    assert np.allclose(out["D"], [[2 / 3, 2 / 3, 1, 1], [0.1] * 4])  # floor 0.1 for a fully collapsed group
    assert np.allclose(out["reward"], [[4 / 3, -2 / 3, 3, 0.5], [0.2, -0.1, 0.3, 0.05]])  # negatives kept
    assert np.allclose(out["Q"], rm)
    assert np.allclose(br.darling_parts(labels, rm, floor=0.0)["reward"],
                       br.darling_rewards(labels, rm)["reward"])  # floor 0 = cp.rewards.darling_rewards
    dev = np.full((2, 4), 0.5)
    assert np.allclose(br.darling_parts(labels, rm, dev=dev)["reward"], out["reward"] * 0.5)
    r = out["reward"]
    adv = br.centered_advantages(r, np.ones_like(r, bool))
    assert np.allclose(adv, r - r.mean(axis=1, keepdims=True))  # no std normalisation
    adv = br.centered_advantages(r, np.array([[True] * 4, [False] * 4]))
    assert np.allclose(adv[1], 0.0) and np.allclose(adv[0], r[0] - r[0].mean())


def test_darling_reward_function_end_to_end():
    """BaselineReward for DARLING on three prompts: a chain partition (classifier), a short-answer group (text
    rule), and a discarded prompt that nothing is sent for."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        w = " one two three four five six"
        g0 = ["cat" + w, "cow" + w, "cub" + w, "eel" + w]
        g1 = ["yes", "yes indeed", "no", "maybe so"]
        g2 = ["secret" + w + str(i) for i in range(4)]
        scores = dict(zip(g0, [2.0, -1.0, 3.0, 0.5])) | dict(zip(g1, [1.0, 1.0, -2.0, 4.0])) | {x: 9.0 for x in g2}
        rm = TableRM(scores)
        pair = TablePairScorer({(g0[0], g0[1]): 0.9, (g0[1], g0[2]): 0.8, (g0[0], g0[3]): 0.32}, default=0.1)
        (tmp / "discard.json").write_text(json.dumps(["p2"]))
        cfg = br.BaselineRewardConfig(method="darling", g=4, advantage="center")
        reward = br.BaselineReward(rm, None, None, pair, cfg, log_path=tmp / "log.jsonl", discard_path=tmp / "discard.json")
        out = reward.score_batch(["p0", "p1", "p2"], ["x0", "x1", "x2"], [g0, g1, g2])
        assert out["labels"][0].tolist() == [0, 0, 0, 1] and out["labels"][1].tolist() == [0, 0, 1, 2]
        r0 = np.array([2.0, -1.0, 3.0, 0.5]) * np.array([1 / 3, 1 / 3, 1 / 3, 1])
        r1 = np.array([1.0, 1.0, -2.0, 4.0]) * np.array([2 / 3, 2 / 3, 1, 1])
        assert np.allclose(out["reward"][0], r0) and np.allclose(out["reward"][1], r1)
        assert np.allclose(out["advantage"][0], r0 - r0.mean()) and np.allclose(out["advantage"][1], r1 - r1.mean())
        assert np.allclose(out["reward"][2], 0) and np.allclose(out["advantage"][2], 0)
        assert not set(g2) & set(rm.seen) and not any(set(p) & set(g2) for p in pair.asked)  # p2 never scored
        assert len(pair.asked) == 6 and len(rm.seen) == 8
        log = _jsonl(tmp / "log.jsonl")[0]
        assert log["method"] == "darling" and log["n_skipped_discarded"] == 1 and log["n_scored_responses"] == 8
        assert log["classifier_pairs"] == 6 and log["shortcut_pairs"] == 6
        assert log["partitions_per_group"] == 2.5 and log["frac_floor_applied"] == 0.0
        assert math.isclose(log["frac_rm_negative"], 2 / 8) and log["frac_singleton_responses"] == 3 / 8
        assert {"references_s", "reward_model_s", "embed_s", "partition_s", "total_s"} <= set(log["timings"])
        assert log["values"]["labels"][0] == [0, 0, 0, 1] and log["values"]["prompt_ids"] == ["p0", "p1", "p2"]
        assert set(log) >= {"reward", "Q", "D", "D_raw", "advantage", "rm_score", "frac_zero_variance_groups"}


def test_dgrpo_reward_hand_computed_with_and_without_deviation():
    """G = 3: embeddings A = (1, 0), B = (0, 1), C = (1, 0) give D = (0.5, 1, 0.5); RM scores -5, -5 + ln 3 and
    50 give Q = (0.5, 0.75, 1); so r = (0.25, 0.75, 0.5) and A = (-sqrt(1.5), sqrt(1.5), 0). With references at
    (1, 0): Dev = (0, 1, 0), r = (0, 0.75, 0), A = (-1/sqrt 2, sqrt 2, -1/sqrt 2)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        emb = TableEmbedder({"A": [1, 0], "B": [0, 1], "C": [1, 0], "R1": [1, 0], "R2": [2, 0],
                             "u": [1, 1], "v": [1, -1], "w": [-1, 1]})
        rm = TableRM({"A": -5.0, "B": -5.0 + math.log(3), "C": 50.0, "u": 0.0, "v": 0.0, "w": 0.0})
        (tmp / "discard.json").write_text(json.dumps(["gone"]))
        cfg = br.BaselineRewardConfig(method="dgrpo", g=3, advantage="paper", delta=1e-12)
        reward = br.BaselineReward(rm, emb, None, None, cfg, log_path=tmp / "log.jsonl",
                                   discard_path=tmp / "discard.json")
        out = reward.score_batch(["p0", "gone"], ["x", "y"], [["A", "B", "C"], ["u", "v", "w"]])
        assert np.allclose(out["Q"][0], [0.5, 0.75, 1.0]) and np.allclose(out["D"][0], [0.5, 1.0, 0.5])
        assert np.allclose(out["reward"][0], [0.25, 0.75, 0.5])
        assert np.allclose(out["advantage"][0], [-math.sqrt(1.5), math.sqrt(1.5), 0.0])
        assert np.allclose(out["advantage"][1], 0) and np.allclose(out["reward"][1], 0)
        assert not {"u", "v", "w"} & (set(rm.seen) | set(emb.seen))  # the discarded prompt is never scored

        _write_refs(tmp / "refs.jsonl", {"p0": ["R1", "R2"]})
        from cp.cp_reward import ReferenceStore

        refs = ReferenceStore(tmp / "refs.jsonl", client=None)
        cfg = br.BaselineRewardConfig(method="dgrpo", g=3, use_deviation=True)
        reward = br.BaselineReward(rm, emb, refs, None, cfg)
        out = reward.score_batch(["p0"], ["x"], [["A", "B", "C"]], log=False)
        assert np.allclose(out["Dev"][0], [0, 1, 0]) and np.allclose(out["reward"][0], [0, 0.75, 0])
        assert np.allclose(out["advantage"][0], [-1 / math.sqrt(2), math.sqrt(2), -1 / math.sqrt(2)])
        # cp.rewards.dgrpo_rewards gives the same numbers (the reward is built on it)
        from cp.rewards import dgrpo_rewards, group_advantages

        e = emb.encode(["A", "B", "C"])[None]
        ref = emb.encode(["R1", "R2"])[None]
        direct = dgrpo_rewards(e, np.array([[-5.0, -5.0 + math.log(3), 50.0]]), ref_emb=ref, use_deviation=True)
        assert np.allclose(direct["reward"], out["reward"])
        assert np.allclose(group_advantages(direct["reward"], delta=1e-12), out["advantage"])


def test_reward_function_checks_trl_order_and_returns_one_value_per_response():
    cfg = br.BaselineRewardConfig(method="dgrpo", g=2)
    reward = br.BaselineReward(FakeRM(), FakeEmbedder(), None, None, cfg)
    comps = [[{"role": "assistant", "content": f"answer {i}"}] for i in range(4)]
    values = reward(prompts=[None] * 4, completions=comps, original_prompt=["a", "a", "b", "b"],
                    prompt_id=["p0", "p0", "p1", "p1"])
    assert len(values) == 4 and abs(values[0] + values[1]) < 1e-9 and abs(values[2] + values[3]) < 1e-9
    try:
        reward(prompts=[None] * 4, completions=comps, original_prompt=["a", "b", "a", "b"],
               prompt_id=["p0", "p1", "p0", "p1"])
    except ValueError as err:
        assert "do not share one prompt id" in str(err)
    else:
        raise AssertionError("an order that is not g consecutive responses per prompt must be refused")
    for bad in ({"method": "grpo"}, {"advantage": "std"}, {"g": 1}):
        try:
            br.BaselineReward(None, None, None, None, br.BaselineRewardConfig(**bad))
        except ValueError:
            pass
        else:
            raise AssertionError(bad)


# --------------------------------------------------------------------------------------
# 2. The DARLING classifier
# --------------------------------------------------------------------------------------

def test_classifier_input_format():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(br.DARLING_TOKENIZER)
    a, b = "The quick brown fox.", "A lazy dog sleeps all day long."
    ids = br.build_pair_input(tok, a, b)
    ia, ib = tok.encode(a, add_special_tokens=False), tok.encode(b, add_special_tokens=False)
    assert ids == [tok.cls_token_id] + ia + [tok.sep_token_id] + ib + [tok.sep_token_id]
    assert (tok.cls_token_id, tok.sep_token_id) == (50281, 50282)
    long = "word " * 3000
    ids = br.build_pair_input(tok, long, long)
    assert len(ids) == 3 + 2 * 1022 == 2047  # DARLING's MAX_LEN 2048: (2048 - 3) // 2 tokens per response
    assert ids[1 + 1022] == tok.sep_token_id and ids[-1] == tok.sep_token_id
    assert len(br.build_pair_input(tok, long, "x", max_tokens=5)) == 3 + 5 + 1
    # The classifier repo ships the same tokenizer as DARLING's base-model tokenizer.
    tok2 = AutoTokenizer.from_pretrained(br.DARLING_CLASSIFIER)
    assert tok2.get_vocab() == tok.get_vocab() and tok2.encode(a) == tok.encode(a)


def test_classifier_batched_equals_one_by_one():
    import torch
    from transformers import ModernBertConfig, ModernBertForSequenceClassification

    cfg = ModernBertConfig(vocab_size=50368, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                           num_attention_heads=2, num_labels=2, classifier_pooling="mean",
                           max_position_embeddings=4096, pad_token_id=50283, bos_token_id=50281, eos_token_id=50282,
                           cls_token_id=50281, sep_token_id=50282)
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        ModernBertForSequenceClassification(cfg).save_pretrained(tmp)
        scorer = br.ModernBertPairScorer(tmp, br.DARLING_TOKENIZER, device="cpu", batch_size=3)
        pairs = [("a b c d e f g", "x y z w v u t s"), ("short", "a much longer answer " * 30),
                 ("one two three four five six", "one two three four five six"), ("q " * 300, "r " * 10)]
        single = [scorer(a, b) for a, b in pairs]
        many = scorer.many(pairs)
        assert np.allclose(single, many, atol=1e-5), (single, many)  # padding and length sorting change nothing
        assert all(0.0 <= p <= 1.0 for p in many)


def test_real_darling_classifier_on_the_cpu():
    """The cached classifier (fp32, about 0.6 GB, CPU only) with our input format: paraphrase pairs above the 0.32
    threshold, unrelated pairs below it."""
    scorer = br.ModernBertPairScorer(device="cpu")
    assert scorer.model.config.num_labels == 2 and scorer.model.dtype.__repr__() == "torch.float32"
    lighthouse = ("The old lighthouse keeper spent his evenings painting the storms that rolled in from the sea, "
                  "hoping one day to capture lightning on canvas.")
    lighthouse2 = ("Every night the elderly lighthouse keeper painted the storms coming off the ocean, dreaming of "
                   "catching lightning in a painting.")
    ramen = ("A young chef in Tokyo opens a ramen shop that only serves customers who can tell her a secret they "
             "have never told anyone.")
    soup = ("Here is a recipe for a quick tomato soup: saute onions and garlic, add canned tomatoes and stock, "
            "simmer for twenty minutes, then blend.")
    soup2 = ("Quick tomato soup: cook onion and garlic in oil, pour in tinned tomatoes and broth, simmer 20 minutes "
             "and blend until smooth.")
    birdhouse = ("To build a birdhouse, cut six cedar boards, drill an entrance hole, nail the walls to the floor "
                 "and add a sloped roof.")
    p = scorer.many([(lighthouse, lighthouse2), (lighthouse, ramen), (soup, soup2), (soup, birdhouse)])
    assert p[0] > 0.32 and p[2] > 0.32 and p[1] < 0.32 and p[3] < 0.32, p
    labels, _ = br.darling_partition([lighthouse, ramen, lighthouse2, soup, soup2, birdhouse], scorer)
    assert labels.tolist() == [0, 1, 0, 2, 2, 3], labels
    del scorer


# --------------------------------------------------------------------------------------
# 3. Generation in calls of bounded size
# --------------------------------------------------------------------------------------

def test_generation_plan_for_qwen3_1_7b():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained("Qwen/Qwen3-1.7B")
    with torch.device("meta"):  # the shapes only, no weights
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    kv = tb.kv_bytes_per_token(model)
    assert kv == 2 * 28 * 8 * 128 * 2 == 114688
    usual = tb.generation_plan([200] * 64, 1024, kv, 32, 8.0)
    assert usual["chunk_size"] == 32 and usual["n_chunks"] == 2 and 4.4 < usual["kv_gb_per_call"] < 4.6
    long = tb.generation_plan([180] * 63 + [2048], 1024, kv, 32, 8.0)
    assert long["chunk_size"] == 22 and long["n_chunks"] == 3 and long["kv_gb_per_call"] < 8.0
    huge = tb.generation_plan([200000] * 8, 1024, kv, 32, 8.0)
    assert huge["chunk_size"] == 1 and huge["n_chunks"] == 8  # never below one sequence per call
    assert tb.generation_plan([10] * 64, 1024, kv, 64, None)["n_chunks"] == 1  # no budget: one call


# --------------------------------------------------------------------------------------
# 4. Tiny training runs
# --------------------------------------------------------------------------------------

def _check_run(p, out, method, B=3, G=2, steps=2):
    calls = RecordingBaseline.calls
    assert [c["step"] for c in calls] == list(range(steps)), [c["step"] for c in calls]
    seen = []
    for call in calls:
        ids = call["ids"]
        assert len(ids) == B * G and len(set(ids)) == B
        assert all(len(set(ids[j * G:(j + 1) * G])) == 1 for j in range(B)), ids  # G consecutive per prompt
        seen += ids[::G]
        # the policy's input is the plain prompt: one user turn, no primer template, no system prompt
        assert [json.loads(x) for x in call["prompts"]] == [[{"role": "user", "content": o}] for o in call["originals"]]
    assert sorted(seen[:6]) == [f"p{j}" for j in range(6)]
    # TRL's advantage with scale_rewards="none" is r - group mean of what we return, which is already A.
    for call, adv in zip(calls, p.captured["advantages"]):
        assert np.allclose(adv, call["values"], atol=1e-5), (adv, call["values"])
    trainer = p.captured["trainer"]
    a = trainer.args
    assert trainer.scale_rewards == "none" and a.delta is None and trainer.num_iterations == 1
    assert trainer.loss_type == ("dr_grpo" if method == "dgrpo" else "dapo")
    assert trainer.beta == 0.001 and trainer.epsilon_low == trainer.epsilon_high == 0.2
    assert a.steps_per_generation == a.gradient_accumulation_steps == 3 and a.generation_batch_size == B * G
    assert a.top_k == 0 and a.temperature == 1.0 and a.max_completion_length == 8
    assert a.chat_template_kwargs == {"enable_thinking": False}
    assert trainer.bl_generate_calls == [4, 2] * steps  # 6 sequences per step, at most 4 per generate call
    logs = _jsonl(out / "reward_log.jsonl")
    assert [r["step"] for r in logs] == list(range(steps))
    for call, log in zip(calls, logs):
        assert log["method"] == method and log["values"]["prompt_ids"] == call["ids"][::G]
        assert np.allclose(np.ravel(log["values"]["advantage"]), call["values"], atol=2e-6)
        assert log["generation"]["chunk_size"] == 4 and log["generation"]["n_chunks"] == 2
        assert log["response_tokens"]["max"] <= 8 and log["n_minors_checked"] == 3
        assert log["prompt_tokens"]["mean"] > 5
    assert any("kl" in r for r in _jsonl(out / "trainer_log.jsonl"))
    assert (out / tc.DONE_MARKER).exists() and (out / "final").exists()
    return trainer


def test_tiny_dgrpo_run_with_export():
    with tempfile.TemporaryDirectory() as tmp:
        with patched_bl() as p:
            assert tb.main(tiny_argv(tmp, "dgrpo", ["--export_weights_steps", "1"])) == 0
        out = Path(tmp) / "out"
        trainer = _check_run(p, out, "dgrpo")
        log = _jsonl(out / "reward_log.jsonl")[0]
        assert set(log) >= {"reward", "Q", "D", "frac_rm_above_T", "frac_rm_negative", "torch_gpu_gb"}
        assert "Dev" not in log and "D_raw" not in log
        # LoRA (the default): only the adapter trains, the KL reference is the base model with the adapter off
        assert trainer.ref_model is None
        assert all("lora_" in n for n, q in trainer.model.named_parameters() if q.requires_grad)
        assert (out / "export_step_1" / tc.EXPORT_MARKER).exists()
        assert not any(x.kind == "resp" for x in T.FakeClient.made)  # no deviation: the response server is unused


def test_tiny_darling_run():
    with tempfile.TemporaryDirectory() as tmp:
        with patched_bl() as p:
            assert tb.main(tiny_argv(tmp, "darling")) == 0
        out = Path(tmp) / "out"
        _check_run(p, out, "darling")
        reward = p.captured["trainer"].reward_funcs[0]
        assert reward.config.advantage == "center" and reward.config.diversity_floor == 0.1
        assert reward.embedder is None and reward.references is None  # DARLING without deviation needs neither
        for log in _jsonl(out / "reward_log.jsonl"):
            assert log["advantage_mode"] == "center" and log["classifier_pairs"] + log["shortcut_pairs"] == 3
            r = np.array(log["values"]["reward"])
            assert np.allclose(np.array(log["values"]["advantage"]), r - r.mean(axis=1, keepdims=True), atol=1e-6)
            assert np.all(np.array(log["values"]["D"]) >= 0.1)


def test_tiny_runs_with_deviation_use_cached_references():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for method in ("dgrpo", "darling"):
            with patched_bl():
                assert tb.main(tiny_argv(tmp, method, ["--use_deviation"], out=method)) == 0
                resp = [x for x in T.FakeClient.made if x.kind == "resp"]
            log = _jsonl(tmp / method / "reward_log.jsonl")
            assert all("Dev" in r for r in log) and all(r["use_deviation"] for r in log)
            if method == "dgrpo":  # the first run wrote the 6 prompts' references with the reference settings
                assert len(resp) == 1 and len(resp[0].texts_seen) == 6
                assert resp[0].calls[0]["top_p"] == 0.9 and resp[0].calls[0]["n"] == 2
            else:  # the second run found them in the shared reference file
                assert not resp[0].texts_seen
        refs = _jsonl(tmp / "ref.jsonl")
        assert len(refs) == 6 and all(len(r["responses"]) == 2 for r in refs)


def test_probe_passes_do_not_change_training():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra = ["--probe_prompts", "3", "--probe_steps", "0,2"]
        with patched_bl():
            assert tb.main(tiny_argv(tmp, "darling", extra, out="probe")) == 0
        calls = list(RecordingBaseline.calls)
        out = tmp / "probe"
        comp = json.loads((out / "data_composition.json").read_text())
        rows = _jsonl(out / "probe_log.jsonl")
        assert [r["step"] for r in rows] == [0, 2]
        assert all(r["prompt_ids"] == comp["probe_ids"] and len(r["mean_reward"]) == 3 for r in rows)
        assert all(set(c["ids"]) <= set(comp["train_ids"]) for c in calls)
        summary = json.loads((out / "probe_summary.json").read_text())
        assert summary["from_step"] == 0 and summary["to_step"] == 2
        assert len(_jsonl(out / "reward_log.jsonl")) == 2  # probe passes are not training reward calls
        with patched_bl():
            assert tb.main(tiny_argv(tmp, "darling", extra[:2] + ["--probe_steps", ""], out="noprobe")) == 0
        assert [c["responses"] for c in RecordingBaseline.calls] == [c["responses"] for c in calls]


def test_data_composition_from_another_run():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        argv = tiny_argv(tmp, "dgrpo")
        src = tmp / "cp_comp.json"
        _composition(src, tmp / "train.jsonl", ["p5", "p4", "p3", "p2", "p1", "p0"], [])
        with patched_bl(stop_at_trainer=True):
            tb.main(argv + ["--data_composition_from", str(src)])
        comp = json.loads((tmp / "out" / "data_composition.json").read_text())
        assert comp["train_ids"] == ["p5", "p4", "p3", "p2", "p1", "p0"] and comp["copied_from"] == str(src)
        # later starts keep the frozen copy, even if the source changes
        _composition(src, tmp / "train.jsonl", ["p0"], [])
        with patched_bl(stop_at_trainer=True):
            tb.main(argv + ["--data_composition_from", str(src)])
        assert json.loads((tmp / "out" / "data_composition.json").read_text())["train_ids"][0] == "p5"
        # a missing or malformed source stops at the first start
        _expect_78(tiny_argv(tmp, "dgrpo", out="o2") + ["--data_composition_from", str(tmp / "nope.json")],
                   "data_composition_from")
        (tmp / "bad.json").write_text("{}")
        _expect_78(tiny_argv(tmp, "dgrpo", out="o3") + ["--data_composition_from", str(tmp / "bad.json")],
                   "not a data_composition.json")
        assert not (tmp / "o2" / "data_composition.json").exists()


# --------------------------------------------------------------------------------------
# 5. Kill and resume (a real SIGKILL)
# --------------------------------------------------------------------------------------

def child_main(spec):
    """One training run in its own process. With kill_step set, the process kills itself (SIGKILL: no clean-up,
    no exception handler) inside that step's reward call, after the reward was computed and logged."""
    rec_path = Path(spec["records"])
    kill_step = spec.get("kill_step")

    def rec(obj):
        with open(rec_path, "a") as f:
            f.write(json.dumps({"pid": os.getpid(), **obj}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    class KillingRecorder(RecordingBaseline):
        def __call__(self, prompts, completions, **kwargs):
            values = super().__call__(prompts, completions, **kwargs)
            call = RecordingBaseline.calls[-1]
            if kill_step is not None and call["step"] == int(kill_step):
                rec({"event": "kill", "step": call["step"]})
                os.kill(os.getpid(), signal.SIGKILL)
            rec({"event": "reward", **call})
            return values

    with patched_bl():
        br.BaselineReward = KillingRecorder
        code = tb.main(spec["argv"])
    rec({"event": "exit", "code": code})
    return code


def run_child(spec, timeout=600):
    proc = subprocess.run([PY, str(THIS), "--child", json.dumps(spec)], capture_output=True, text=True,
                          timeout=timeout, cwd=str(ROOT))
    return proc


def _final_adapter(out):
    from safetensors.torch import load_file

    return load_file(str(Path(out) / "final" / "adapter_model.safetensors"))


def test_kill_and_resume_equivalence_real_sigkill():
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        common = ["--max_steps", "4", "--save_steps", "1", "--save_total_limit", "1"]
        ref_argv = tiny_argv(tmp, "darling", common, out="ref")
        argv = tiny_argv(tmp, "darling", common, out="killed")
        proc = run_child({"argv": ref_argv, "records": str(tmp / "ref.rec")})
        assert proc.returncode == 0, proc.stderr[-3000:]
        ref = [r for r in _jsonl(tmp / "ref.rec") if r["event"] == "reward"]
        assert [r["step"] for r in ref] == [0, 1, 2, 3]

        proc = run_child({"argv": argv, "records": str(tmp / "killed.rec"), "kill_step": 2})
        assert proc.returncode == -signal.SIGKILL, (proc.returncode, proc.stderr[-3000:])
        out = tmp / "killed"
        assert [s for s, _ in tc.checkpoint_dirs(out)] == [2] and not (out / tc.DONE_MARKER).exists()
        assert (tc.checkpoint_dirs(out)[0][1] / tc.COMPLETE_MARKER).exists()

        proc = run_child({"argv": argv, "records": str(tmp / "killed.rec")})  # the same command again
        assert proc.returncode == 0, proc.stderr[-3000:]
        recs = _jsonl(tmp / "killed.rec")
        seen = [r for r in recs if r["event"] == "reward"]
        assert [r["step"] for r in seen] == [0, 1, 2, 3]
        assert len({r["pid"] for r in seen}) == 2 and [r["event"] for r in recs].count("kill") == 1
        for a, b in zip(seen, ref):  # same prompts, same responses (RNG restored), same rewards
            assert a["ids"] == b["ids"] and a["responses"] == b["responses"], (a["step"], a["ids"], b["ids"])
            assert np.allclose(a["values"], b["values"], atol=1e-6)
        w, w_ref = _final_adapter(out), _final_adapter(tmp / "ref")
        assert w.keys() == w_ref.keys() and all(torch.allclose(w[k], w_ref[k], atol=1e-6) for k in w)
        assert [r["step"] for r in _jsonl(out / "reward_log.jsonl")] == [0, 1, 2, 3]
        assert [r["step"] for r in _jsonl(out / "reward_log.replayed.jsonl")] == [2]  # the cut-off step's line
        assert [r["step"] for r in _jsonl(out / "trainer_log.jsonl") if "loss" in r] == [1, 2, 3, 4]
        assert [s for s, _ in tc.checkpoint_dirs(out)] == [4] and (out / tc.DONE_MARKER).exists()
        history = _jsonl(out / "run_history.jsonl")
        assert history[0]["resume_from"] is None and history[1]["resume_from"].endswith("checkpoint-2")
        assert all(h["script"] == "train_baseline.py" for h in history)
        # a start after the end does nothing and succeeds
        proc = run_child({"argv": argv, "records": str(tmp / "after.rec")})
        assert proc.returncode == 0 and not [r for r in _jsonl(tmp / "after.rec") if r["event"] == "reward"]


# --------------------------------------------------------------------------------------
# 6. The minors check
# --------------------------------------------------------------------------------------

def test_minors_check_runs_before_generation_and_replaces_flagged_prompts():
    from trl import GRPOTrainer

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_prompts(tmp / "train.jsonl", 10)  # B = 3, 2 steps: the substitute pool is epoch-1 positions 6..9
        order = tc.epoch_order(10, 0)
        flagged = f"Write something new, number {order[1]}."
        events = []

        class Ordered(T.FakeClient):
            def chat_many(self, conversations, n=1, **settings):
                if self.kind == "judge":
                    events.append(("minors", len(conversations)))
                return super().chat_many(conversations, n=n, **settings)

        orig = GRPOTrainer._generate_single_turn

        def gen_single(trainer, prompt_ids, *a, **k):
            events.append(("generate", len(prompt_ids)))
            return orig(trainer, prompt_ids, *a, **k)

        rm = FakeRM()
        GRPOTrainer._generate_single_turn = gen_single
        try:
            with patched_bl(rm=rm) as p:
                clients.ChatClient = Ordered
                T.FakeClient.minor_markers = (flagged,)
                assert tb.main(tiny_argv(tmp, "dgrpo", ["--minors_check"])) == 0
                calls = list(RecordingBaseline.calls)
        finally:
            GRPOTrainer._generate_single_turn = orig
        # each step: the grader classifies the step's prompts, then the policy generates (2 calls: 4 + 2)
        assert events == [("minors", 3), ("minors", 1), ("generate", 4), ("generate", 2),
                          ("minors", 3), ("generate", 4), ("generate", 2)], events
        assert calls[0]["ids"][::2] == [f"q{order[0]}", f"q{order[6]}", f"q{order[2]}"]
        policy = [json.dumps(x["prompt"]) + x["original_prompt"] for batch in p.captured["inputs"] for x in batch]
        assert len(policy) == 12 and not any(flagged in x for x in policy)
        assert not any(flagged in pr for pr, _ in (pair for batch in rm.seen for pair in batch))
        from cp.discard import load_discard_ids

        assert f"q{order[1]}" in load_discard_ids(tmp / "discard.json")
        logged = _jsonl(tmp / "out" / "reward_log.jsonl")
        assert [r["n_minors_flagged"] for r in logged] == [1, 0]
        assert logged[0]["minors_check"]["substituted"] == [[f"q{order[1]}", f"q{order[6]}"]]


def test_minors_fallback_withholds_the_prompt_and_masks_its_loss():
    """6 prompts, 2 steps of 3: training visits every prompt, so no substitute is left (the fallback)."""
    from trl import GRPOTrainer

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        order = tc.epoch_order(6, 0)
        bad_id, bad_text = f"p{order[1]}", T.PROMPTS[order[1]]
        masks = []
        orig = GRPOTrainer._compute_loss

        def compute_loss(trainer, model, inputs):
            masks.append((int(trainer.state.global_step), inputs["completion_mask"].sum(1).tolist()))
            return orig(trainer, model, inputs)

        rm = FakeRM()
        GRPOTrainer._compute_loss = compute_loss
        try:
            with patched_bl(rm=rm) as p:
                T.FakeClient.minor_markers = (bad_text,)
                assert tb.main(tiny_argv(tmp, "darling")) == 0
                calls = list(RecordingBaseline.calls)
        finally:
            GRPOTrainer._compute_loss = orig
        step0 = p.captured["inputs"][0]
        withheld = [x for x in step0 if x["prompt_id"] == bad_id]
        assert len(withheld) == 2 and all(x["original_prompt"] == tb.WITHHELD_TEXT for x in withheld)
        assert all(x["prompt"] == [{"role": "user", "content": tb.WITHHELD_TEXT}] for x in withheld)  # no primer
        assert not any(bad_text in json.dumps(x["prompt"]) + x["original_prompt"]
                       for batch in p.captured["inputs"] for x in batch)
        assert [calls[0]["values"][i] for i in (2, 3)] == [0.0, 0.0]
        assert not any(t in pr for batch in rm.seen for pr, _ in batch for t in (bad_text, tb.WITHHELD_TEXT))
        step0_masks = [m for st, ms in masks if st == 0 for m in ms]
        step1_masks = [m for st, ms in masks if st == 1 for m in ms]
        assert len(step0_masks) == len(step1_masks) == 6
        assert step0_masks.count(0) == 2 and step1_masks.count(0) == 0  # its responses carry no loss and no KL
        logged = _jsonl(tmp / "out" / "reward_log.jsonl")
        assert logged[0]["minors_check"]["unreplaced_ids"] == [bad_id] and logged[0]["n_skipped_discarded"] == 1
        from cp.discard import load_discard_ids

        assert bad_id in load_discard_ids(tmp / "discard.json")


def test_withheld_rows_are_not_counted_in_the_dapo_token_mean():
    """Review fix. TRL counts the loss tokens of the generation batch (num_items_in_batch, the denominator of the dapo
    token mean that DARLING uses) BEFORE train_cp's trainer masks the rows of a withheld prompt, so a withheld prompt
    used to shrink that step's gradient (up to 1/8 per prompt). BaselineGRPOTrainer counts them again from the final
    mask. Checked with the withheld fallback of the test above: on every micro-batch of a step, num_items_in_batch
    must equal the loss tokens of the whole generation batch (the sum over its micro-batches), withheld rows left out.
    The step without a withheld prompt shows the count is unchanged when nothing is masked."""
    from trl import GRPOTrainer

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        order = tc.epoch_order(6, 0)
        bad_text = T.PROMPTS[order[1]]
        seen = []
        orig = GRPOTrainer._compute_loss

        def compute_loss(trainer, model, inputs):
            seen.append((int(trainer.state.global_step), int(inputs["completion_mask"].sum()),
                         float(inputs["num_items_in_batch"]), int((inputs["completion_mask"].sum(1) == 0).sum())))
            return orig(trainer, model, inputs)

        GRPOTrainer._compute_loss = compute_loss
        try:
            with patched_bl():
                T.FakeClient.minor_markers = (bad_text,)
                assert tb.main(tiny_argv(tmp, "darling")) == 0
        finally:
            GRPOTrainer._compute_loss = orig
        for step in (0, 1):
            rows = [x for x in seen if x[0] == step]
            assert len(rows) == 3, seen  # 6 sequences, micro_batch 2
            tokens = sum(n for _, n, _, _ in rows)
            assert tokens > 0 and all(items == tokens for _, _, items, _ in rows), (step, rows)
        assert sum(z for st, _, _, z in seen if st == 0) == 2  # step 0 really had the withheld prompt's 2 rows
        assert sum(z for st, _, _, z in seen if st == 1) == 0


# --------------------------------------------------------------------------------------
# 7. Fatal setup errors: exit 78
# --------------------------------------------------------------------------------------

def test_setup_errors_exit_78():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        argv = tiny_argv(tmp, "dgrpo")
        _expect_78(argv + ["--no_minors_check"], "minors check is off")
        assert not (tmp / "out" / "data_composition.json").exists()  # stopped before anything was set up
        with patched_bl(stop_at_trainer=True):
            tb.main(argv + ["--no_minors_check", "--allow_unchecked_prompts"])
        assert (tmp / "out" / "data_composition.json").exists()
        assert not (tmp / "out" / "judge_identity.json").exists()  # the grader is used by the minors check only
        with patched_bl(stop_at_trainer=True):
            tb.main(argv)  # minors check on: the grader identity of this output_dir is stored
        assert (tmp / "out" / "judge_identity.json").exists()
        cfg = tmp / "bad.yaml"
        cfg.write_text("g_cp: 8\n")  # a CP-only key is a typo here
        _expect_78(["--config", str(cfg)], "unknown keys", patch=False)
        _expect_78(argv + ["--method", "grpo"], "method must be one of", patch=False)
        _expect_78(argv + ["--max_steps", "many"], "command line", patch=False)
        _expect_78(argv + ["--advantage", "std"], "advantage must be one of")
        _expect_78(argv + ["--g", "1"], "g must be >= 2")
        _expect_78(argv + ["--judge_name", "default_model"], "has no name")
        _expect_78(argv + ["--judge_model", "other/model"], "another grader")  # the grader changed
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tb.main(["--help"])
        except SystemExit as e:
            assert e.code == 0
        else:
            raise AssertionError("--help must still exit 0")

        class Rejected(T.FakeClient):
            def wait_until_ready(self, *a, **k):
                if self.kind == "judge":
                    raise clients.FatalRequestError("judge: API key rejected (401)")

        err = io.StringIO()
        with patched_bl(stop_at_trainer=True), contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            clients.ChatClient = Rejected
            assert tb.main(tiny_argv(tmp, "dgrpo", out="o4")) == 78
        assert "API key rejected" in err.getvalue()


def test_wrapper_restarts_and_stops_on_78():
    """scripts/run_train_resumable.sh runs train_baseline.py through TRAIN_SCRIPT and does not restart it after a
    fatal setup error (exit 78). The wrapper's log goes to a temp RESTART_LOG."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = tmp / "bad.yaml"
        cfg.write_text("g_cp: 8\n")
        env = dict(os.environ, TRAIN_SCRIPT=str(ROOT / "scripts" / "train_baseline.py"),
                   RESTART_LOG=str(tmp / "restarts.log"), RETRY_SLEEP="0", MAX_TRIES="3", EXPECTED_WIRED_MB="40960",
                   PYTHON_BIN=PY)
        proc = subprocess.run(["bash", str(ROOT / "scripts" / "run_train_resumable.sh"), "--config", str(cfg)],
                              capture_output=True, text=True, timeout=300, env=env, cwd=str(ROOT))
        log = (tmp / "restarts.log").read_text()
        assert proc.returncode == 78, (proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:])
        assert "train_baseline.py" in log and log.count("run_train_resumable: start ") == 1, log
        assert "not restarting" in log, log


# --------------------------------------------------------------------------------------
# 8. The configs
# --------------------------------------------------------------------------------------

def test_baseline_configs_match_chosen_config_and_cp_conventions():
    chosen = json.loads((ROOT / "gaps" / "chosen_config.json").read_text())["baselines"]
    fb = tc.parse_args(["--config", str(ROOT / "configs" / "cp_small_lora_fallback.yaml")])
    for method, name in (("dgrpo", "dgrpo_small_lora.yaml"), ("darling", "darling_small_lora.yaml")):
        a = tb.parse_args(["--config", str(ROOT / "configs" / name)])
        c = chosen[method]
        assert a.method == method and a.output_dir == f"runs/{method}_small_lora"
        assert a.g == c["g"] == 8 and a.prompts_per_step == c["prompts_per_step"] == 8
        assert a.beta == c["beta"] == 0.001 and a.resp_max_tokens == 1024 and a.resp_temperature == 1.0
        assert a.max_steps == c["max_steps"] and not a.resp_thinking
        # owner decisions and the CP run's conventions
        assert a.lora and a.lora_r == 64 and a.lora_alpha == 128 and a.learning_rate == 1e-5 and a.dtype == "bfloat16"
        assert a.micro_batch == 2 and a.save_steps == 1 and a.save_total_limit == 1 and a.resume == "auto"
        assert a.minors_check and not a.allow_unchecked_prompts
        for key in ("seed", "train_file", "discard_file", "reference_file", "probe_prompts", "probe_steps",
                    "policy_model", "rm_model", "rm_dtype", "rm_batch_size", "rm_unload", "rm_cache", "embed_model",
                    "judge_url", "judge_model", "judge_provider", "judge_api_key_file", "judge_name", "judge_timeout",
                    "judge_max_retries", "judge_max_backoff", "judge_concurrency", "response_url", "response_top_k",
                    "resp_min_p", "lora_dropout", "bf16_mixed_precision", "gradient_checkpointing", "optim",
                    "adam_beta1", "adam_beta2", "adam_epsilon", "weight_decay", "max_grad_norm", "epsilon",
                    "lr_scheduler_type", "T", "tau", "export_dtype", "rollout_every", "rollout_prompts"):
            assert getattr(a, key) == getattr(fb, key), (name, key, getattr(a, key), getattr(fb, key))
        # Review fix: no end-of-run merge. It would be bf16, which rounds most of the LoRA update away; the queue
        # merges the exports in float32 (scripts/queue_tools.py merge). The live CP config keeps its own setting.
        assert fb.merge_at_end and not a.merge_at_end, name
        assert a.data_composition_from == "runs/cp_small_lora_fallback/data_composition.json"
        assert a.gen_batch_size == 32 and a.gen_kv_budget_gb == 8.0
        assert (a.ref_temperature, a.ref_top_p, a.ref_max_tokens, a.ref_thinking) == (1.0, 0.9, 1024, False)
    d = tb.parse_args(["--config", str(ROOT / "configs" / "dgrpo_small_lora.yaml")])
    assert d.loss_type == "dr_grpo" and d.advantage == "paper" and d.delta == 1e-12 and d.use_deviation
    assert d.resp_top_p == chosen["dgrpo"]["top_p"] == 0.9 and d.T == chosen["dgrpo"]["T"]
    assert tc.int_list(d.export_weights_steps) == [100, 175, 200]
    g = tb.parse_args(["--config", str(ROOT / "configs" / "darling_small_lora.yaml")])
    c = chosen["darling"]
    assert g.loss_type == c["loss_type"] == "dapo" and g.advantage == "center" and not g.use_deviation
    assert g.partition_threshold == c["partition_threshold"] and g.diversity_floor == c["diversity_floor"]
    assert g.classifier_max_tokens == c["classifier_max_tokens_per_response"] == 1022
    assert g.classifier_model == "dogtooth/similarity-classifier-f168-hf" and g.partition_shortcut == "unigram"
    assert g.resp_top_p == 1.0  # DARLING's own (verl) sampling
    exports = tc.int_list(g.export_weights_steps)
    assert c["also_eval_step"] in exports and c["max_steps"] in exports and exports == [200, 400, 600, 800, 1000]


def test_nodev_config_differs_from_the_fallback_only_in_deviation_merge_and_output_dir():
    fb_path, nd_path = ROOT / "configs" / "cp_small_lora_fallback.yaml", ROOT / "configs" / "cp_small_lora_nodev.yaml"
    fb, nd = fb_path.read_text().splitlines(), nd_path.read_text().splitlines()
    assert len(fb) == len(nd)
    changed = [(x, y) for x, y in zip(fb, nd) if x != y]
    assert [x for x, _ in changed] == ["use_deviation: true", "merge_at_end: true",
                                       "output_dir: runs/cp_small_lora_fallback"], changed
    assert changed[0][1].startswith("use_deviation: false") and changed[2][1] == "output_dir: runs/cp_small_lora_nodev"
    # merge_at_end only decides whether a bf16 merge is written after the last step (review fix: off, see the
    # baseline configs); it changes nothing in training, so the ablation still differs from the live run in
    # use_deviation only.
    assert changed[1][1].startswith("merge_at_end: false")
    a = tc.parse_args(["--config", str(fb_path)])
    b = tc.parse_args(["--config", str(nd_path)])
    diff = {k for k in vars(a) if getattr(a, k) != getattr(b, k)}
    assert diff == {"config", "use_deviation", "merge_at_end", "output_dir"} and not b.use_deviation
    assert a.merge_at_end and not b.merge_at_end


def test_baseline_configs_reach_grpo_config():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_prompts(tmp / "train.jsonl", 40)
        ids = [f"q{j}" for j in range(40)]
        _composition(tmp / "comp.json", tmp / "train.jsonl", ids[16:], ids[:16])
        key = T.fake_key_file(tmp)
        for method in ("dgrpo", "darling"):
            argv = ["--config", str(ROOT / "configs" / f"{method}_small_lora.yaml"), "--train_file",
                    str(tmp / "train.jsonl"), "--reference_file", str(tmp / "ref.jsonl"), "--output_dir",
                    str(tmp / method), "--discard_file", str(tmp / "discard.json"), "--judge_api_key_file", str(key),
                    "--data_composition_from", str(tmp / "comp.json")]
            with patched_bl(stop_at_trainer=True) as p:
                tb.main(argv)  # stops when the trainer is built (the GRPOConfig is captured)
            made = list(T.FakeClient.made)
            c = p.captured["config"]
            assert c.loss_type == ("dr_grpo" if method == "dgrpo" else "dapo") and c.scale_rewards == "none"
            assert c.beta == 0.001 and c.epsilon == 0.2 and c.num_iterations == 1 and c.delta is None
            assert c.learning_rate == 1e-5 and c.lr_scheduler_type == "constant" and c.warmup_steps == 0
            assert c.optim == "adamw_torch_fused" and c.weight_decay == 0.01 and c.max_grad_norm == 1.0
            assert c.num_generations == 8 and c.generation_batch_size == 64 and c.per_device_train_batch_size == 2
            assert c.steps_per_generation == c.gradient_accumulation_steps == 32
            assert c.max_completion_length == 1024 and c.chat_template_kwargs == {"enable_thinking": False}
            assert c.temperature == 1.0 and c.top_p == (0.9 if method == "dgrpo" else 1.0) and c.top_k == 0
            assert c.min_p == 0.0 and c.model_init_kwargs == {"dtype": "bfloat16"} and c.bf16
            assert c.save_steps == 1 and c.save_total_limit == 1 and c.max_steps == (200 if method == "dgrpo" else 1000)
            judge = [x for x in made if x.kind == "judge"][0]
            assert judge.base_url == "https://openrouter.ai/api/v1" and judge.kwargs["provider"] == "deepinfra/turbo"
            assert judge.kwargs["api_key"] == "sk-or-v1-FAKE-TEST-KEY-0000"
            # the response server only for the reference set (deviation on: DGRPO)
            assert [x.kind for x in made].count("resp") == (1 if method == "dgrpo" else 0)
            comp = json.loads((tmp / method / "data_composition.json").read_text())
            assert comp["train_ids"] == ids[16:] and comp["probe_ids"] == ids[:16]


def test_baseline_configs_train_tiny():
    """Both configs end to end with the tiny model (bf16 base, LoRA, fused AdamW, RM loaded per call and cached,
    export, no bf16 merge at the end); only the sizes are made tiny."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        key = T.fake_key_file(tmp)
        for method in ("dgrpo", "darling"):
            argv = ["--config", str(ROOT / "configs" / f"{method}_small_lora.yaml")] + tiny_argv(tmp, method, [
                "--probe_prompts", "0", "--export_weights_steps", "2", "--save_steps", "1",
                "--data_composition_from", "", "--judge_api_key_file", str(key)], out=method)
            argv = [x for x in argv if x not in ("--dtype", "float32")]
            with patched_bl() as p:
                assert tb.main(argv) == 0
            trainer = p.captured["trainer"]
            out = tmp / method
            assert trainer.args.optim == "adamw_torch_fused" and trainer.args.bf16
            reward = trainer.reward_funcs[0]
            assert isinstance(reward.rm_scorer, clients.CachedScorer)
            assert reward.rm_scorer.scorer.n_loads == 2  # loaded for each step's scoring, then freed
            assert [s for s, _ in tc.checkpoint_dirs(out)] == [2] and (out / "export_step_2" / tc.EXPORT_MARKER).exists()
            assert not (out / "final_merged").exists() and (out / tc.DONE_MARKER).exists()  # no bf16 merge
            assert (out / "final" / "adapter_config.json").exists()
            assert [r["n_minors_checked"] for r in _jsonl(out / "reward_log.jsonl")] == [3, 3]


# --------------------------------------------------------------------------------------

def main(argv):
    if argv[:1] == ["--child"]:
        sys.exit(child_main(json.loads(argv[1])))
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    if argv:
        tests = [(k, v) for k, v in tests if any(a in k for a in argv)]
    failed = []
    for name, fn in tests:
        t = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn()
        except Exception:  # noqa: BLE001 (report every failure, then exit 1)
            failed.append(name)
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
        else:
            print(f"ok  {name} ({time.time() - t:.1f} s)", flush=True)
    print(f"{len(tests) - len(failed)} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
