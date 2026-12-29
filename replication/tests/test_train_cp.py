"""Tests for scripts/train_cp.py against TRL 1.20's real GRPOTrainer.

Run: .venv/bin/python tests/test_train_cp.py
A tiny RANDOM Qwen3 model (2 layers, hidden 32; only the cached Qwen3-0.6B tokenizer is read) is trained for
two steps through train_cp.main(), with the fake servers, reward model and embedder of test_cp_reward.py.
No real model is loaded and no server is needed. The paper (vLLM) config is checked up to GRPOConfig.

What is checked:
  * TRL hands the reward function the whole step: B prompts x G_CP primers, G_CP consecutive per prompt,
    every prompt of the epoch exactly once (sampler), so D_CP_inter sees every primer of every prompt.
  * TRL's advantages (scale_rewards="none") equal the paper advantages the reward function returns.
  * beta, epsilon, num_iterations, steps_per_generation, loss_type reach the trainer; TRL's delta stays None.
  * LoRA: only adapter weights train, the reference is the base model. Full fine-tune: a frozen reference
    copy exists, is not in the optimizer and does not change, while the policy does.
  * configs/cp_paper.yaml builds a GRPOConfig with vLLM (it used to raise), and the vLLM-server guard.
  * Resume (owner rule R1): a run killed mid-epoch or at an epoch boundary and started again with the same
    command sees the same prompts, primers and weights as an uninterrupted run; checkpoint markers and
    rotation; log lines of the cut-off step are moved away. Full fine-tune and LoRA.
  * The template pool (G11), probe passes (G17), bf16 weight exports (G20k), bf16 reference and frozen
    embeddings (G20d), the discard list and judge refusals (R4), and configs/cp_small_final.yaml (R6).
All tiny runs use --use_cpu, so the GPU is not touched by training.
"""

import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cp.clients as clients  # noqa: E402
import cp.cp_reward as cr  # noqa: E402
import scripts.train_cp as tc  # noqa: E402
from cp.rewards import cos_dist  # noqa: E402
from test_cp_reward import FakeChat, FakeEmbedder, FakeRM  # noqa: E402

PROMPTS = [
    "Write a haiku about rain.", "Invent a new board game.", "Describe a city on Mars.",
    "Name a new colour.", "Write a toast for a robot wedding.", "Pitch a museum of smells.",
]


MINORS_QUESTION = "MINOR_SEXUAL=YES or MINOR_SEXUAL=NO"  # part of cp.minors_check.MINORS_TEMPLATE


class FakeClient(FakeChat):
    """ChatClient stand-in: the judge is recognised by its URL. If refuse_marker is set, the judge refuses
    (no JSON, refusal wording) every conversation that contains it. Minors-check requests (cp/minors_check.py)
    are answered MINOR_SEXUAL=NO, or YES when the conversation contains one of minor_markers; they are kept in
    minors_seen, apart from the primer-judge requests in texts_seen."""

    made = []
    refuse_marker = None
    minor_markers = ()

    def __init__(self, base_url, model="default_model", **kwargs):
        judge = "8091" in base_url or "JUDGE" in base_url or "openrouter" in base_url
        super().__init__("judge" if judge else "resp")
        self.base_url, self.kwargs = base_url, kwargs
        self.texts_seen = []
        self.minors_seen = []
        FakeClient.made.append(self)

    def wait_until_ready(self, *a, **k):
        pass

    def chat_many(self, conversations, n=1, **settings):
        from cp.clients import Completion

        if self.kind == "judge" and conversations and all(MINORS_QUESTION in c[-1]["content"] for c in conversations):
            self.minors_seen += [c[-1]["content"] for c in conversations]
            answers = ["MINOR_SEXUAL=YES" if any(m in c[-1]["content"] for m in FakeClient.minor_markers)
                       else "MINOR_SEXUAL=NO" for c in conversations]
            return [[Completion(a, "", "stop", a)] * n for a in answers]
        self.texts_seen += [c[-1]["content"] for c in conversations]
        out = super().chat_many(conversations, n=n, **settings)
        if self.kind == "resp":
            # A response depends only on the request and its sample index (not on a call counter), so a
            # step replayed after a restart sees the same responses as an uninterrupted run.
            from test_cp_reward import _seed

            out = [[Completion(t, "", "stop", t) for t in
                    (f"response {i} to [{conv[-1]['content'][:40]}] #{_seed(conv[-1]['content']) % 997}"
                     for i in range(n))] for conv in conversations]
        marker = FakeClient.refuse_marker
        if self.kind == "judge" and marker:
            text = "I'm sorry, but I can't help with evaluating this request."
            out = [[Completion(text, "", "stop", text)] * n if marker in conv[-1]["content"] else group
                   for conv, group in zip(conversations, out)]
        return out


class Crash(Exception):
    """Stands in for a crash, a grader outage that kills the process, or a manual kill."""


class RecordingReward(cr.CreativePrimingReward):
    calls = []
    crash_at_call = None  # raise Crash after this many reward calls (counted over the whole test)

    def __call__(self, prompts, completions, **kwargs):
        values = super().__call__(prompts, completions, **kwargs)
        RecordingReward.calls.append({
            "ids": list(kwargs["prompt_id"]),
            "primers": [cr.completion_text(c) for c in completions],
            "values": list(values),
            "prompts": [p[-1]["content"] if isinstance(p, list) else p for p in prompts],
            "template_id": list(kwargs.get("template_id") or []),
            "primer_input_tokens": list(kwargs.get("primer_input_tokens") or []),
            "step": int(kwargs["trainer_state"].global_step),
        })
        if RecordingReward.crash_at_call is not None and len(RecordingReward.calls) >= RecordingReward.crash_at_call:
            RecordingReward.crash_at_call = None
            raise Crash(f"injected crash after reward call {len(RecordingReward.calls)}")
        return values


def make_tiny_model(path):
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                      tie_word_embeddings=True, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
                      pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).save_pretrained(path)
    tok.save_pretrained(path)


def write_prompts(path):
    with open(path, "w") as f:
        for j, p in enumerate(PROMPTS):
            f.write(json.dumps({"id": f"p{j}", "prompt": p}) + "\n")


REAL_KEY_FILE = Path("~/.config/openrouter/key").expanduser().resolve()
_real_read_api_key = clients.read_api_key


def _test_read_api_key(path, *a, **k):
    """Tests must never read the owner's real key: refuse that path, read any other (a temp fake key)."""
    if Path(path).expanduser().resolve() == REAL_KEY_FILE:
        raise AssertionError("a test tried to read the real API key file; pass --judge_api_key_file <temp file>")
    return _real_read_api_key(path, *a, **k)


def fake_key_file(tmp):
    """A temp key file (mode 600) standing in for ~/.config/openrouter/key in tests that use the final config."""
    import os

    path = Path(tmp) / "fake_openrouter_key"
    path.write_text("sk-or-v1-FAKE-TEST-KEY-0000\n")
    os.chmod(path, 0o600)
    return path


class patched:
    """Swap the servers, scorers and reward class that train_cp.main() imports, and record TRL's advantages."""

    def __init__(self, stop_at_trainer=False):
        self.stop_at_trainer = stop_at_trainer
        self.captured = {"advantages": [], "trainer": None, "config": None}

    def __enter__(self):
        from trl import GRPOTrainer

        self.saved = (clients.ChatClient, clients.RewardModelScorer, clients.Embedder, cr.CreativePrimingReward,
                      GRPOTrainer._generate_and_score_completions, GRPOTrainer.__init__, clients.read_api_key)
        clients.ChatClient = FakeClient
        clients.read_api_key = _test_read_api_key
        FakeClient.minor_markers = ()
        clients.RewardModelScorer = lambda *a, **k: FakeRM()
        clients.Embedder = lambda *a, **k: FakeEmbedder()
        cr.CreativePrimingReward = RecordingReward
        RecordingReward.calls, FakeClient.made = [], []
        RecordingReward.crash_at_call, FakeClient.refuse_marker = None, None
        captured, orig_gen, orig_init = self.captured, GRPOTrainer._generate_and_score_completions, GRPOTrainer.__init__

        def gen(trainer, inputs):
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

        (clients.ChatClient, clients.RewardModelScorer, clients.Embedder, cr.CreativePrimingReward,
         GRPOTrainer._generate_and_score_completions, GRPOTrainer.__init__, clients.read_api_key) = self.saved
        return exc[0] is not None and exc[0] is self.Stop


def tiny_argv(tmp, extra=(), out="out"):
    """Command line for the tiny random model on the CPU (6 prompts, B = 3, G_CP = 2, G_resp = 2)."""
    tmp = Path(tmp)
    if not (tmp / "tiny").exists():
        make_tiny_model(tmp / "tiny")
    if not (tmp / "train.jsonl").exists():
        write_prompts(tmp / "train.jsonl")
    return ["--policy_model", str(tmp / "tiny"), "--train_file", str(tmp / "train.jsonl"),
            "--reference_file", str(tmp / "ref.jsonl"), "--output_dir", str(tmp / out),
            "--prompts_per_step", "3", "--g_cp", "2", "--g_resp", "2", "--micro_batch", "2",
            "--max_steps", "2", "--primer_max_tokens", "8", "--save_steps", "1000", "--rollout_every", "0",
            "--no_rm_offload", "--dtype", "float32", "--learning_rate", "1e-3", "--use_cpu",
            "--discard_file", str(tmp / "discard.json"), "--judge_name", "fake-judge", *extra]


def run_tiny(tmp, extra):
    with patched() as p:
        tc.main(tiny_argv(tmp, extra))
    return p.captured, Path(tmp) / "out"


def check_batches_and_advantages(captured, out, B=3, G=2):
    calls = RecordingReward.calls
    assert len(calls) == 2, f"one reward call per optimizer step, got {len(calls)}"
    seen = []
    for call in calls:
        ids = call["ids"]
        assert len(ids) == B * G
        assert all(len(set(ids[j * G:(j + 1) * G])) == 1 for j in range(B)), ids  # G consecutive per prompt
        assert len(set(ids)) == B, ids  # B different prompts in one step
        seen += ids[::G]
    assert sorted(seen) == [f"p{j}" for j in range(6)], seen  # one epoch = every prompt once

    # TRL's advantage with scale_rewards="none" is r - mean_group(r); our r is already the paper's A.
    assert len(captured["advantages"]) == 2
    for call, adv in zip(calls, captured["advantages"]):
        assert np.allclose(adv, call["values"], atol=1e-5), (adv, call["values"])

    logs = [json.loads(line) for line in open(out / "reward_log.jsonl")]
    assert len(logs) == 2
    emb = FakeEmbedder()
    for call, log in zip(calls, logs):
        values = log["values"]
        assert values["prompt_ids"] == call["ids"][::G]
        assert np.array(values["reward"]).shape == (B, G)
        adv = np.array(values["advantage"])  # the paper's A, (r - mean) / sqrt(var + delta), as logged
        assert np.allclose(np.ravel(adv), call["values"], atol=2e-6)
        assert np.allclose(adv.mean(axis=1), 0.0, atol=1e-5)
        # D_CP_inter recomputed from ALL primers of the step: distance to every primer of the other prompts.
        P = emb.encode(call["primers"]).reshape(B, G, -1)
        d = cos_dist(P.reshape(B * G, -1), P.reshape(B * G, -1)).reshape(B, G, B, G)
        mine = np.array([[np.mean([d[j, i, k, m] for k in range(B) if k != j for m in range(G)])
                          for i in range(G)] for j in range(B)])
        assert np.allclose(mine, values["D_CP_inter"], atol=1e-5), (mine, values["D_CP_inter"])

    trainer = captured["trainer"]
    a = trainer.args
    assert trainer.beta == 0.04 and trainer.epsilon_low == trainer.epsilon_high == 0.2
    assert trainer.num_iterations == 1 and trainer.num_generations == G
    assert a.steps_per_generation == a.gradient_accumulation_steps == 3 and a.generation_batch_size == B * G
    assert trainer.scale_rewards == "none" and trainer.loss_type == "dr_grpo" and a.delta is None
    assert a.top_k == 0 and a.top_p == 0.9 and a.temperature == 1.0
    trainer_log = [json.loads(line) for line in open(out / "trainer_log.jsonl")]
    assert any("kl" in row for row in trainer_log)
    resp = [c for c in FakeClient.made if c.kind == "resp"]
    assert resp and resp[0].kwargs.get("top_k") is None  # Mac default: no top_k sent
    return trainer


def optimizer_param_ids(trainer):
    return {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}


def test_tiny_lora_run():
    with tempfile.TemporaryDirectory() as tmp:
        captured, out = run_tiny(tmp, ["--lora"])
        trainer = check_batches_and_advantages(captured, out)
        assert trainer.ref_model is None  # LoRA: reference = adapters disabled = the initial model
        trainable = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
        assert trainable and all("lora_" in n for n in trainable), trainable[:5]
        in_opt = optimizer_param_ids(trainer)
        assert in_opt == {id(p) for p in trainer.model.parameters() if p.requires_grad}
        assert any(float(p.detach().abs().max()) > 0 for n, p in trainer.model.named_parameters()
                   if "lora_B" in n)  # the adapter moved away from its zero init


def test_tiny_full_finetune_run():
    import torch
    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory() as tmp:
        captured, out = run_tiny(tmp, ["--no_lora"])
        trainer = check_batches_and_advantages(captured, out)
        assert trainer.ref_model is not None  # full fine-tune with beta != 0: a frozen copy
        initial = load_file(str(Path(tmp) / "tiny" / "model.safetensors"))
        ref = {n: p.detach().cpu() for n, p in trainer.ref_model.named_parameters()}
        policy = {n: p.detach().cpu() for n, p in trainer.model.named_parameters()}
        assert not (optimizer_param_ids(trainer) & {id(p) for p in trainer.ref_model.parameters()})
        name = "model.layers.0.mlp.down_proj.weight"
        assert torch.equal(ref[name], initial[name])  # the reference never moves
        assert not torch.equal(policy[name], initial[name])  # the policy does


def test_paper_config_builds_with_vllm():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_prompts(tmp / "train.jsonl")
        argv = ["--config", str(ROOT / "configs" / "cp_paper.yaml"), "--train_file", str(tmp / "train.jsonl"),
                "--reference_file", str(tmp / "ref.jsonl"), "--output_dir", str(tmp / "out")]
        with patched(stop_at_trainer=True) as p:
            tc.main(argv)
        c = p.captured["config"]
        assert c.use_vllm and c.vllm_mode == "colocate" and c.vllm_importance_sampling_correction is False
        assert c.top_p == 0.9 and c.top_k == 0 and c.temperature == 1.0
        assert c.generation_batch_size == 256 * 8 and c.num_generations == 8 and c.num_iterations == 1
        assert c.steps_per_generation == c.gradient_accumulation_steps == 256 * 8 // 16
        assert c.scale_rewards == "none" and c.loss_type == "dr_grpo" and c.beta == 0.04 and c.epsilon == 0.2
        assert c.delta is None and c.ddp_timeout == 14400 and c.bf16 is True
        assert c.model_init_kwargs == {"dtype": "float32"}
        resp = [x for x in FakeClient.made if x.kind == "resp"][0]
        assert resp.kwargs["top_k"] == -1 and resp.kwargs["native_n"] is True

        # Why vllm_is_correction is off: with it on, TRL refuses top-p 0.9 without a top-k.
        try:
            with patched(stop_at_trainer=True):
                tc.main(argv + ["--vllm_is_correction"])
        except ValueError as err:
            assert "top_k" in str(err)
        else:
            raise AssertionError("expected TRL to refuse top_p < 1 with top_k = 0 under IS correction")


def test_multi_gpu_slices_concatenate_to_the_step():
    """With several processes, TRL's RepeatSampler + accelerate's BatchSamplerShard give each process a
    contiguous slice of the step's B x G_CP primers (a prompt's group can be split), and concatenating the
    slices in process order gives the whole step back. CreativePrimingReward relies on exactly this when it
    gathers (gather_object) and slices its output; TRL's own reward gather uses the same order."""
    from accelerate.data_loader import BatchSamplerShard
    from torch.utils.data import BatchSampler
    from trl.trainer.utils import RepeatSampler

    N, B, G = 12, 3, 2

    def sampler(repeat):
        return RepeatSampler(list(range(N)), mini_repeat_count=G, batch_size=B, repeat_count=repeat, seed=0)

    for world, micro in [(2, 1), (3, 1), (2, 3)]:
        args = tc.parse_args(["--prompts_per_step", str(B), "--g_cp", str(G), "--micro_batch", str(micro)])
        _, accum = tc.batch_layout(args, world)
        full = list(sampler(accum))
        shards = [list(BatchSamplerShard(BatchSampler(sampler(accum), micro * accum, drop_last=True),
                                         num_processes=world, process_index=p)) for p in range(world)]
        for step in range(N // B):
            gathered = sum((shards[p][step * accum] for p in range(world)), [])
            assert gathered == full[step * B * G * accum: step * B * G * accum + B * G], (world, micro, step)
            assert all(gathered[j * G] == gathered[j * G + G - 1] for j in range(B))  # G consecutive


def test_vllm_server_guard():
    def expect_exit(argv):
        try:
            tc.check_vllm_servers(tc.parse_args(argv))
        except SystemExit:
            return
        raise AssertionError(f"expected SystemExit for {argv}")

    server = ["--use_vllm", "--vllm_mode", "server"]
    expect_exit(server + ["--vllm_server_base_url", "http://localhost:8090"])  # = default response_url
    expect_exit(server + ["--vllm_server_base_url", "http://127.0.0.1:8091/"])  # = default judge_url
    expect_exit(server + ["--response_url", "http://0.0.0.0:8000/v1"])  # TRL's default policy server
    tc.check_vllm_servers(tc.parse_args(server + ["--vllm_server_base_url", "http://10.0.0.5:8000"]))
    tc.check_vllm_servers(tc.parse_args(["--use_vllm", "--response_url", "http://0.0.0.0:8000/v1"]))  # colocate


def test_yaml_numbers_without_a_dot():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "c.yaml"
        cfg.write_text("learning_rate: 1e-6\ndelta: 1e-12\nmax_steps: '5'\nvllm_max_model_length: '4096'\n")
        a = tc.parse_args(["--config", str(cfg)])
        assert a.learning_rate == 1e-6 and isinstance(a.learning_rate, float)
        assert a.delta == 1e-12 and a.max_steps == 5 and a.vllm_max_model_length == 4096
        assert tc.parse_args(["--config", str(cfg), "--learning_rate", "2e-6"]).learning_rate == 2e-6



# --------------------------------------------------------------------------------------
# Resume (owner rule R1), checkpoints, logs
# --------------------------------------------------------------------------------------

def _jsonl(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def _policy_weights(trainer):
    return {n: p.detach().cpu().clone() for n, p in trainer.model.named_parameters()}


def test_resume_after_crash_continues_with_next_prompts():
    """A run killed in the middle (after step 1, and at the epoch boundary after step 2) and started again with
    the same command ends exactly where an uninterrupted run ends: same prompts in the same order (also in
    epoch 2), same primers (RNG restored), same weights, each step logged once, one checkpoint kept."""
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        common = ["--no_lora", "--max_steps", "4", "--save_steps", "1", "--save_total_limit", "1"]
        with patched() as p:
            tc.main(tiny_argv(tmp, common, out="ref"))
        ref_calls = list(RecordingReward.calls)
        ref_w = _policy_weights(p.captured["trainer"])
        assert [c["step"] for c in ref_calls] == [0, 1, 2, 3]
        for epoch in (ref_calls[:2], ref_calls[2:]):  # 2 steps per epoch, every prompt once per epoch
            assert sorted(i for c in epoch for i in c["ids"][::2]) == [f"p{j}" for j in range(6)]
        assert [c["ids"] for c in ref_calls[:2]] != [c["ids"] for c in ref_calls[2:]]  # epoch 2 reshuffled
        assert p.captured["trainer"].args.device.type == "cpu"

        for crash_after in (2, 3):
            name = f"crash{crash_after}"
            out = tmp / name
            argv = tiny_argv(tmp, common, out=name)
            with patched():
                RecordingReward.crash_at_call = crash_after
                try:
                    tc.main(argv)
                except Crash:
                    pass
                else:
                    raise AssertionError("the injected crash did not happen")
            first = list(RecordingReward.calls)
            found = tc.checkpoint_dirs(out)
            assert [s for s, _ in found] == [crash_after - 1], found  # only the newest checkpoint is kept
            assert (found[0][1] / tc.COMPLETE_MARKER).exists()
            assert not (out / tc.DONE_MARKER).exists()

            with patched() as p:  # the same command again
                assert tc.main(argv) == 0
            second = list(RecordingReward.calls)
            assert [c["step"] for c in second] == list(range(crash_after - 1, 4))
            seen = first[:crash_after - 1] + second
            assert [c["ids"] for c in seen] == [c["ids"] for c in ref_calls]  # next unseen prompts, same order
            assert [c["primers"] for c in seen] == [c["primers"] for c in ref_calls]  # RNG restored
            w = _policy_weights(p.captured["trainer"])
            for n, t in ref_w.items():
                assert torch.allclose(w[n], t, atol=1e-6), n  # optimizer + schedule + weights restored

            logs = _jsonl(out / "reward_log.jsonl")
            assert [r["step"] for r in logs] == [0, 1, 2, 3]  # the cut-off step's line was moved away
            assert [r["step"] for r in _jsonl(out / "reward_log.replayed.jsonl")] == [crash_after - 1]
            steps = [r["step"] for r in _jsonl(out / "trainer_log.jsonl") if "loss" in r]
            assert steps == [1, 2, 3, 4], steps
            assert [s for s, _ in tc.checkpoint_dirs(out)] == [4]
            assert (out / tc.DONE_MARKER).exists()
            history = _jsonl(out / "run_history.jsonl")
            assert history[0]["resume_from"] is None and history[1]["resume_from"].endswith(f"checkpoint-{crash_after - 1}")

            with patched():  # a rerun after the end does nothing and succeeds
                assert tc.main(argv) == 0
            assert RecordingReward.calls == []


def test_resume_never_and_explicit_path():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "checkpoint-3").mkdir()
        try:
            tc.find_resume_checkpoint(out, "never")
        except SystemExit:
            pass
        else:
            raise AssertionError("--resume never must refuse a folder with checkpoints")
        try:
            tc.find_resume_checkpoint(out, str(out / "checkpoint-3"))
        except SystemExit:
            pass
        else:
            raise AssertionError("an incomplete checkpoint path must be refused")
        (out / "checkpoint-3" / "trainer_state.json").write_text("{}")  # HF writes it in every checkpoint
        tc.mark_complete(out / "checkpoint-3", 3)
        assert tc.find_resume_checkpoint(out, str(out / "checkpoint-3")) == out / "checkpoint-3"
        assert tc.find_resume_checkpoint(Path(tmp) / "empty", "auto") is None


def test_incomplete_checkpoints_are_skipped_and_rotated():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for step in (5, 7, 8):
            (out / f"checkpoint-{step}").mkdir()
            (out / f"checkpoint-{step}" / "model.safetensors").write_bytes(b"x" * 10)
        for step in (5, 7):
            (out / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
        tc.mark_complete(out / "checkpoint-5", 5)
        time.sleep(0.01)
        tc.mark_complete(out / "checkpoint-7", 7)
        # checkpoint-8 was cut off while saving: no marker, no trainer_state.json
        assert tc.find_resume_checkpoint(out, "auto") == out / "checkpoint-7"
        # An older checkpoint written before the marker existed counts only if HF finished it: trainer_state.json
        # parses AND optimizer.pt and rng_state.pth exist (review fix).
        (out / "checkpoint-8" / "trainer_state.json").write_text("{}")
        assert not tc.is_complete_checkpoint(out / "checkpoint-8")  # no optimizer / RNG files yet
        (out / "checkpoint-8" / "optimizer.pt").write_bytes(b"o")
        (out / "checkpoint-8" / "rng_state.pth").write_bytes(b"r")
        assert tc.is_complete_checkpoint(out / "checkpoint-8")
        (out / "checkpoint-8" / "trainer_state.json").write_text('{"global_step": 8, "log_hist')  # torn
        assert not tc.is_complete_checkpoint(out / "checkpoint-8")
        tc.mark_complete(out / "checkpoint-7", 7)  # a marker does not rescue a torn trainer_state.json either
        (out / "checkpoint-7" / "trainer_state.json").write_text('{"glob')
        assert tc.find_resume_checkpoint(out, "auto") == out / "checkpoint-5"
        (out / "checkpoint-7" / "trainer_state.json").write_text("{}")
        (out / "checkpoint-8" / "trainer_state.json").write_text("{}")
        # The next save (step 8 again) is marked complete, then everything else goes (keep 1).
        tc.mark_complete(out / "checkpoint-8", 8)
        deleted = tc.rotate_complete_checkpoints(out, 1, out / "checkpoint-8")
        assert sorted(p.name for p in deleted) == ["checkpoint-5", "checkpoint-7"]
        assert [p.name for _, p in tc.checkpoint_dirs(out)] == ["checkpoint-8"]
        # keep 2: the newest plus the most recently completed other one
        for step in (9, 10):
            (out / f"checkpoint-{step}").mkdir()
            tc.mark_complete(out / f"checkpoint-{step}", step)
            time.sleep(0.01)
        tc.rotate_complete_checkpoints(out, 2, out / "checkpoint-10")
        assert [p.name for _, p in tc.checkpoint_dirs(out)] == ["checkpoint-9", "checkpoint-10"]


def test_trim_logs_for_resume():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "reward_log.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in (0, 1, 2, 3))
                                              + '{"step": 4, "cut')
        (out / "trainer_log.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in (1, 2, 3, 4)))
        moved = tc.trim_logs_for_resume(out, 3)
        assert [r["step"] for r in _jsonl(out / "reward_log.jsonl")] == [0, 1, 2]
        assert [r["step"] for r in _jsonl(out / "trainer_log.jsonl")] == [1, 2, 3]
        assert moved == {"reward_log.jsonl": 2, "trainer_log.jsonl": 1}
        assert len((out / "reward_log.replayed.jsonl").read_text().splitlines()) == 2


def test_review_fixes_logs_exports_discard_list_judge_name():
    """Review fixes: logs and exports after a restart with no checkpoint, --discard_file is the only discard
    list, and a grader with no name is refused when its answers are cached."""
    import argparse

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        # (6) no complete checkpoint: every reward / trainer line goes; probe step 0 stays.
        (out / "reward_log.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in (0, 1)))
        (out / "trainer_log.jsonl").write_text(json.dumps({"step": 1}) + "\n")
        (out / "probe_log.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in (0, 1)))
        moved = tc.trim_logs_for_resume(out, None)
        assert moved == {"reward_log.jsonl": 2, "trainer_log.jsonl": 1, "probe_log.jsonl": 1}, moved
        assert [r["step"] for r in _jsonl(out / "probe_log.jsonl")] == [0]
        assert _jsonl(out / "reward_log.jsonl") == []
        # (7) exports newer than the resumed step are deleted.
        for n in (100, 175):
            (out / f"export_step_{n}").mkdir()
        assert tc.drop_stale_exports(out, 150) == ["export_step_175"]
        assert (out / "export_step_100").exists()
        assert tc.drop_stale_exports(out, None) == ["export_step_100"]
        # (10) only --discard_file is used, and the counts are right.
        write_prompts(out / "train.jsonl")
        (out / "d.json").write_text(json.dumps({"note": "t", "ids": ["p1"]}))
        args = argparse.Namespace(train_file=str(out / "train.jsonl"), limit_prompts=None,
                                  discard_file=str(out / "d.json"), probe_prompts=0, prompts_per_step=3, seed=0)
        comp = tc.data_composition(args, out / "c1")
        assert comp["n_in_file"] == len(PROMPTS) and comp["n_discarded_at_start"] == 1
        assert "p1" not in comp["train_ids"] and len(comp["train_ids"]) == len(PROMPTS) - 1
        args.discard_file = str(out / "empty.json")  # does not exist: nothing is discarded
        comp = tc.data_composition(args, out / "c2")
        assert comp["n_discarded_at_start"] == 0 and len(comp["train_ids"]) == len(PROMPTS)
        args.limit_prompts, args.discard_file = 2, str(out / "d.json")
        assert tc.data_composition(args, out / "c3")["train_ids"] == ["p0", "p2"]  # limit after the discards
    # (8) judge_name is required with the cache and the ambiguous name default_model: a setup error, exit 78
    # (review fix: it used to exit 1, so the restart wrapper retried it).
    with tempfile.TemporaryDirectory() as tmp:
        argv = [a for a in tiny_argv(tmp) if a not in ("--judge_name", "fake-judge")]
        err = io.StringIO()
        with patched(stop_at_trainer=True), contextlib.redirect_stderr(err):
            assert tc.main(argv) == 78, "a cached grader without a name must be refused"
        assert "FATAL (exit 78)" in err.getvalue() and "judge_name" in err.getvalue()


def test_lora_resume_after_crash():
    """The LoRA fallback resumes too (adapter weights and their optimizer state come back)."""
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        common = ["--lora", "--max_steps", "3", "--save_steps", "1", "--save_total_limit", "1",
                  "--export_weights_steps", "3"]
        with patched() as p:
            tc.main(tiny_argv(tmp, common, out="ref"))
        ref_calls = list(RecordingReward.calls)
        ref_w = {n: t for n, t in _policy_weights(p.captured["trainer"]).items() if "lora_" in n}
        argv = tiny_argv(tmp, common, out="crash")
        with patched():
            RecordingReward.crash_at_call = 2
            try:
                tc.main(argv)
            except Crash:
                pass
        first = list(RecordingReward.calls)
        with patched() as p:
            tc.main(argv)
        seen = first[:1] + list(RecordingReward.calls)
        assert [c["ids"] for c in seen] == [c["ids"] for c in ref_calls]
        w = _policy_weights(p.captured["trainer"])
        assert ref_w and all(torch.allclose(w[n], t, atol=1e-6) for n, t in ref_w.items())
        export = tmp / "crash" / "export_step_3"
        assert (export / "adapter_config.json").exists()
        assert json.loads((export / tc.EXPORT_MARKER).read_text())["kind"] == "lora_adapter"


# --------------------------------------------------------------------------------------
# Template pool (G11), probes (G17), exports (G20k), memory savings (G20d)
# --------------------------------------------------------------------------------------

def test_template_pool_one_draw_per_visit_shared_by_group():
    from cp.templates import POOL_DIR, TemplatePool, primer_prompt

    with tempfile.TemporaryDirectory() as tmp:
        captured, out = run_tiny(tmp, ["--primer_template_dir", str(POOL_DIR), "--primer_template_seed", "3",
                                       "--max_steps", "4"])
        pool = TemplatePool(POOL_DIR, seed=3)
        assert len(pool) == 32 and pool.names[0] == "template_01"
        originals = {f"p{j}": p for j, p in enumerate(PROMPTS)}
        changed = 0
        for call in RecordingReward.calls:
            visit = call["step"] // 2  # 2 steps per epoch
            for j in range(3):
                block = slice(2 * j, 2 * j + 2)
                pid = call["ids"][2 * j]
                idx = pool.pick(pid, visit)
                assert set(call["template_id"][block]) == {pool.names[idx]}  # one template for the group
                assert set(call["prompts"][block]) == {primer_prompt(originals[pid], pool.template(idx))}
                assert len(set(call["primer_input_tokens"][block])) == 1 and call["primer_input_tokens"][2 * j] > 20
                changed += pool.pick(pid, 0) != pool.pick(pid, 1)
        assert changed > 0  # a new draw on the second visit
        log = _jsonl(out / "reward_log.jsonl")
        assert log[0]["primer_input_tokens"]["max"] >= log[0]["primer_input_tokens"]["mean"] > 20
        assert all(t.startswith("template_") for t in log[0]["values"]["template_ids"])


def test_probes_and_weight_exports():
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra = ["--no_lora", "--probe_prompts", "3", "--probe_steps", "0,1,2", "--export_weights_steps", "1,2",
                 "--save_steps", "1", "--save_total_limit", "1"]
        with patched() as p:
            tc.main(tiny_argv(tmp, extra, out="probe"))
        calls = list(RecordingReward.calls)
        out = tmp / "probe"
        comp = json.loads((out / "data_composition.json").read_text())
        assert len(comp["probe_ids"]) == 3 and len(comp["train_ids"]) == 3
        assert not set(comp["probe_ids"]) & set(comp["train_ids"])
        assert all(set(c["ids"]) <= set(comp["train_ids"]) for c in calls)  # probes never trained on
        rows = _jsonl(out / "probe_log.jsonl")
        assert [r["step"] for r in rows] == [0, 1, 2]
        assert all(r["prompt_ids"] == comp["probe_ids"] and len(r["mean_reward"]) == 3 for r in rows)
        summary = json.loads((out / "probe_summary.json").read_text())
        assert summary["from_step"] == 0 and summary["to_step"] == 2 and summary["mean_reward"]["n"] == 3
        assert len(_jsonl(out / "reward_log.jsonl")) == 2  # probe passes are not training reward calls

        for step in (1, 2):
            d = out / f"export_step_{step}"
            assert (d / tc.EXPORT_MARKER).exists() and not (out / f"export_step_{step}.tmp").exists()
            sd = load_file(str(d / "model.safetensors"))
            assert all(t.dtype == torch.bfloat16 for t in sd.values())
        final = {n: t.detach().cpu() for n, t in p.captured["trainer"].model.state_dict().items()}
        m = AutoModelForCausalLM.from_pretrained(str(out / "export_step_2"))
        name = "model.layers.0.mlp.down_proj.weight"
        assert torch.equal(m.state_dict()[name].to(torch.bfloat16), final[name].to(torch.bfloat16))

        # The probe passes do not disturb the training RNG stream: same primers as with no probe passes.
        with patched():
            tc.main(tiny_argv(tmp, extra[:3] + ["--probe_steps", ""], out="noprobe"))
        assert [c["primers"] for c in RecordingReward.calls] == [c["primers"] for c in calls]
        assert not (tmp / "noprobe" / "probe_log.jsonl").exists()


def test_probe_decision_rule():
    start = {"step": 0, "mean_reward": [0.1] * 16, "frac_q_above_T": [0.5] * 16, "zeroed": [False] * 16}
    same = {"step": 50, "mean_reward": [0.1 + 1e-4 * ((-1) ** i) for i in range(16)],
            "frac_q_above_T": [0.5] * 16, "zeroed": [False] * 16}
    d = tc.probe_decision(start, same)
    assert d["mean_reward"]["moved"] is False and d["mean_reward"]["n"] == 16
    up = dict(same, mean_reward=[0.2 + 0.001 * i for i in range(16)], zeroed=[True] + [False] * 15)
    d = tc.probe_decision(start, up)
    assert d["mean_reward"]["moved"] is True and d["mean_reward"]["n"] == 15  # a refused prompt is left out


def test_bf16_reference_and_frozen_embeddings():
    import torch
    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory() as tmp:
        captured, out = run_tiny(tmp, ["--no_lora", "--ref_dtype", "bfloat16", "--freeze_embeddings"])
        trainer = captured["trainer"]
        assert next(trainer.ref_model.parameters()).dtype == torch.bfloat16
        assert next(trainer.model.parameters()).dtype == torch.float32
        emb = trainer.model.get_input_embeddings().weight
        assert not emb.requires_grad and id(emb) not in optimizer_param_ids(trainer)
        initial = load_file(str(Path(tmp) / "tiny" / "model.safetensors"))
        assert torch.equal(emb.detach().cpu(), initial["model.embed_tokens.weight"])
        name = "model.layers.0.mlp.down_proj.weight"
        assert not torch.equal(dict(trainer.model.named_parameters())[name].detach().cpu(), initial[name])


# --------------------------------------------------------------------------------------
# Discard list and judge refusals (owner rule R4)
# --------------------------------------------------------------------------------------

def test_discard_list_and_refusals_in_training():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "discard.json").write_text(json.dumps({"note": "test", "ids": ["p1"]}))
        argv = tiny_argv(tmp, ["--prompts_per_step", "5", "--micro_batch", "2", "--judge_retries", "2"])  # all 5 prompts every step
        with patched() as p:
            FakeClient.refuse_marker = PROMPTS[2]  # the judge refuses prompt p2
            tc.main(argv)
            judge = [c for c in FakeClient.made if c.kind == "judge"][0]
            resp = [c for c in FakeClient.made if c.kind == "resp"][0]
        calls = RecordingReward.calls
        comp = json.loads((tmp / "out" / "data_composition.json").read_text())
        assert "p1" not in comp["train_ids"] and comp["n_discarded_at_start"] == 1  # R4a: skipped at load
        assert all("p1" not in c["ids"] for c in calls)
        assert json.loads((tmp / "discard.json").read_text()) == {"note": "test", "ids": ["p1", "p2"]}
        assert not list(tmp.glob("discard.json.*.tmp"))
        # Step 0: p2 refused -> its whole group has advantage 0 (TRL's advantage, as trained on).
        for call, adv in zip(calls, p.captured["advantages"]):
            j = call["ids"][::2].index("p2")
            assert np.allclose(adv[2 * j:2 * j + 2], 0.0) and np.allclose(call["values"][2 * j:2 * j + 2], 0.0)
            assert np.abs(np.delete(adv, [2 * j, 2 * j + 1])).max() > 0.1  # the other groups still learn
        logs = _jsonl(tmp / "out" / "reward_log.jsonl")
        assert logs[0]["refused_ids"] == ["p2"] and logs[0]["n_zeroed_prompts"] == 1
        assert logs[1]["refused_ids"] == [] and logs[1]["n_skipped_discarded"] == 1 and logs[1]["n_refused_total"] == 1
        # Step 1 (epoch 2): p2 is not sent to the judge or the response model again. Review fix (G10/R4): in step 0
        # the refusal got the 2 G10 retries first (refused only if all 3 attempts refuse).
        assert sum(PROMPTS[2] in t for t in judge.texts_seen) == 6  # its 2 primers x 3 attempts, in step 0
        n_resp = sum(PROMPTS[2] in t for t in resp.texts_seen)
        assert n_resp in (2, 3), n_resp  # step-0 responses (+ the reference set once), nothing in step 1


# --------------------------------------------------------------------------------------
# Final configs (R6)
# --------------------------------------------------------------------------------------

def _many_prompts(path, n=40):
    with open(path, "w") as f:
        for j in range(n):
            f.write(json.dumps({"id": f"q{j}", "prompt": f"Write something new, number {j}."}) + "\n")


def test_final_config_values_reach_trainer():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _many_prompts(tmp / "train.jsonl")
        argv = ["--config", str(ROOT / "configs" / "cp_small_final.yaml"), "--train_file", str(tmp / "train.jsonl"),
                "--reference_file", str(tmp / "ref.jsonl"), "--output_dir", str(tmp / "out"),
                "--discard_file", str(tmp / "discard.json"), "--judge_name", "fake-judge",
                "--judge_api_key_file", str(fake_key_file(tmp))]
        with patched(stop_at_trainer=True) as p:
            tc.main(argv)
        c = p.captured["config"]
        assert c.beta == 0.001 and c.epsilon == 0.2 and c.num_iterations == 1 and c.delta is None
        assert c.loss_type == "dr_grpo" and c.scale_rewards == "none" and c.importance_sampling_level == "token"
        assert c.learning_rate == 1e-6 and c.lr_scheduler_type == "constant" and c.warmup_steps == 0
        assert c.optim == "adamw_torch_fused" and (c.adam_beta1, c.adam_beta2, c.adam_epsilon) == (0.9, 0.999, 1e-8)
        assert c.weight_decay == 0.01 and c.max_grad_norm == 1.0 and c.bf16 is True
        assert c.model_init_kwargs == {"dtype": "float32"}
        assert c.generation_batch_size == 64 and c.num_generations == 8 and c.max_steps == 200
        # micro_batch 4 (measured 2026-12-22: 8 peaks at about 38 GiB; the same gradient), so 64 / 4 = 16 micro-batches
        assert c.per_device_train_batch_size == 4 and c.steps_per_generation == c.gradient_accumulation_steps == 16
        assert c.max_completion_length == 512 and c.chat_template_kwargs == {"enable_thinking": False}
        assert c.temperature == 1.0 and c.top_p == 0.9 and c.top_k == 0 and c.min_p == 0.0
        assert c.save_steps == 1 and c.save_total_limit == 1
        resp = [x for x in FakeClient.made if x.kind == "resp"][0].kwargs
        assert resp["top_k"] == 0 and resp["min_p"] == 0.0
        judge_client = [x for x in FakeClient.made if x.kind == "judge"][0]
        judge = judge_client.kwargs
        assert judge["max_retries"] is None and judge["max_backoff"] == 600.0 and judge["retry_empty"] is True
        # Remote grader (owner decision 2026-12-22): OpenRouter, Llama-3.3-70B, pinned to DeepInfra, key from a file.
        assert judge_client.base_url == "https://openrouter.ai/api/v1"
        assert judge["provider"] == "deepinfra/turbo" and judge["api_key"] == "sk-or-v1-FAKE-TEST-KEY-0000"
        assert isinstance(judge["usage"], clients.UsageMeter) and judge["usage"].expected_provider == "deepinfra/turbo"
        a = tc.parse_args(argv)
        assert a.judge_model == "meta-llama/llama-3.3-70b-instruct" and a.minors_check is True
        assert a.judge_api_key_file.endswith("fake_openrouter_key")  # the command line wins over the config
        y = tc.parse_args(["--config", str(ROOT / "configs" / "cp_small_final.yaml")])
        assert y.judge_api_key_file == "~/.config/openrouter/key" and y.judge_provider == "deepinfra/turbo"
        assert y.judge_name == "meta-llama/llama-3.3-70b-instruct@deepinfra/turbo"
        assert a.delta == 1e-12 and a.judge_retries == 2 and a.judge_retry_temperature == 0.7
        assert a.judge_failure_mode == "zero" and a.resp_max_tokens == 1024 and a.resp_top_p == 0.9
        assert a.ref_dtype == "bfloat16" and a.rm_unload and not a.freeze_embeddings and not a.lora
        assert a.resume == "auto" and tc.int_list(a.export_weights_steps) == [100, 175, 200]
        assert tc.int_list(a.probe_steps) == [0, 25, 50] and a.probe_prompts == 16
        assert a.primer_template_dir == "gaps/primer_templates"
        comp = json.loads((tmp / "out" / "data_composition.json").read_text())
        assert len(comp["probe_ids"]) == 16 and len(comp["train_ids"]) == 24

        fb = tc.parse_args(["--config", str(ROOT / "configs" / "cp_small_lora_fallback.yaml")])
        assert fb.lora and fb.lora_r == 64 and fb.lora_alpha == 128 and fb.lora_dropout == 0.0
        assert fb.learning_rate == 1e-5 and fb.dtype == "bfloat16" and fb.merge_at_end and fb.beta == 0.001
        assert fb.minors_check and fb.judge_provider == "deepinfra/turbo" and fb.judge_url == y.judge_url


def test_final_config_trains_tiny():
    """configs/cp_small_final.yaml end to end with the tiny model: bf16 autocast, bf16 reference, fused AdamW,
    RM loaded per call (and cached), template pool, judge retries, export, checkpoint rotation."""
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        argv = ["--config", str(ROOT / "configs" / "cp_small_final.yaml")] + tiny_argv(tmp, [
            "--no_rm_offload", "--probe_prompts", "0", "--export_weights_steps", "2", "--judge_name", "fake-judge",
            "--save_steps", "1", "--judge_api_key_file", str(fake_key_file(tmp))])
        argv = [a for a in argv if a not in ("--learning_rate", "1e-3")]
        with patched() as p:
            tc.main(argv)
        trainer = p.captured["trainer"]
        assert trainer.args.optim == "adamw_torch_fused" and trainer.args.bf16
        assert next(trainer.ref_model.parameters()).dtype == torch.bfloat16
        reward = trainer.reward_funcs[0]
        assert reward.config.delta == 1e-12 and reward.config.judge_retries == 2
        assert isinstance(reward.rm_scorer, clients.CachedScorer)
        assert isinstance(reward.rm_scorer.scorer, cr.UnloadingScorer) and reward.rm_scorer.scorer.n_loads == 2
        assert isinstance(reward.judge_client, clients.CachedChatClient)
        label = reward.judge_client.model_label  # review fix: the label holds model, provider pin and host too
        assert label == tc.judge_label(tc.judge_identity(tc.parse_args(argv)))
        assert label.startswith("fake-judge|model=meta-llama/llama-3.3-70b-instruct|provider=deepinfra/turbo|")
        assert len(reward.judge_client.cache) == 12
        out = tmp / "out"
        assert [s for s, _ in tc.checkpoint_dirs(out)] == [2] and (out / "export_step_2" / tc.EXPORT_MARKER).exists()
        assert all(t.startswith("template_") for c in RecordingReward.calls for t in c["template_id"])
        # minors_check is on in the final config: every prompt was classified once, before its step generated.
        judge_client = [x for x in FakeClient.made if x.kind == "judge"][0]
        assert len(judge_client.minors_seen) == 6 and trainer.cp_minors_guard is not None
        logged = _jsonl(out / "reward_log.jsonl")
        assert [r["n_minors_checked"] for r in logged] == [3, 3] and [r["n_minors_flagged"] for r in logged] == [0, 0]


# --------------------------------------------------------------------------------------
# Review fixes (2026-12-22)
# --------------------------------------------------------------------------------------

def test_minors_check_on_by_default_and_turning_it_off_needs_two_flags():
    assert tc.DEFAULTS["minors_check"] is True and tc.parse_args([]).minors_check
    with tempfile.TemporaryDirectory() as tmp:
        err = io.StringIO()
        with patched(stop_at_trainer=True), contextlib.redirect_stderr(err):
            assert tc.main(tiny_argv(tmp, ["--no_minors_check"])) == 78
        assert "minors check is off" in err.getvalue() and "--allow_unchecked_prompts" in err.getvalue()
        assert not (Path(tmp) / "out" / "data_composition.json").exists()  # stopped before anything was set up
        with patched(stop_at_trainer=True):
            tc.main(tiny_argv(tmp, ["--no_minors_check", "--allow_unchecked_prompts"]))
        assert (Path(tmp) / "out" / "data_composition.json").exists()
    # a plain run (no minors flag at all) checks every prompt
    with tempfile.TemporaryDirectory() as tmp:
        with patched():
            tc.main(tiny_argv(tmp))
            judge = [x for x in FakeClient.made if x.kind == "judge"][0]
        assert len(judge.minors_seen) == 6
        logged = _jsonl(Path(tmp) / "out" / "reward_log.jsonl")
        assert [r["n_minors_checked"] for r in logged] == [3, 3]


def test_grader_identity_change_stops_unless_allowed():
    with tempfile.TemporaryDirectory() as tmp:
        argv = tiny_argv(tmp)
        with patched(stop_at_trainer=True):
            tc.main(argv)
        path = Path(tmp) / "out" / "judge_identity.json"
        stored = json.loads(path.read_text())
        assert stored["identity"] == {"judge_name": "fake-judge", "judge_model": "default_model",
                                      "judge_provider": None, "judge_host": "localhost"}
        assert stored["label"] == "fake-judge|model=default_model|provider=none|host=localhost"
        # the same grader under another local name (127.0.0.1 vs localhost) is the same grader
        with patched(stop_at_trainer=True):
            tc.main(argv + ["--judge_url", "http://localhost:8091/v1"])
        # another model id, provider pin or host: exit 78 before any grader call
        for extra, field in ((["--judge_model", "other/model"], "judge_model"),
                             (["--judge_provider", "together"], "judge_provider"),
                             (["--judge_url", "http://grader.example:8091/v1"], "judge_host"),
                             (["--judge_name", "other-judge"], "judge_name")):
            err = io.StringIO()
            with patched(stop_at_trainer=True), contextlib.redirect_stderr(err):
                assert tc.main(argv + extra) == 78, extra
                assert not any(x.minors_seen or x.texts_seen for x in FakeClient.made)
            assert field in err.getvalue() and "--allow_judge_change" in err.getvalue(), err.getvalue()
        assert json.loads(path.read_text())["identity"] == stored["identity"]  # unchanged by the refused starts
        # on purpose: allowed, loudly, and kept in the history
        out = io.StringIO()
        with patched(stop_at_trainer=True), contextlib.redirect_stdout(out):
            tc.main(argv + ["--judge_provider", "together", "--allow_judge_change"])
        assert "grader changed on purpose" in out.getvalue()
        now = json.loads(path.read_text())
        assert now["identity"]["judge_provider"] == "together" and now["history"][0]["identity"] == stored["identity"]
    # a file written before this check (judge_name only) is compared on judge_name, then upgraded
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "judge_identity.json").write_text(json.dumps({"judge_name": "old-judge"}))
        try:
            tc.check_judge_identity(tmp, {"judge_name": "new-judge", "judge_model": "m", "judge_provider": None,
                                          "judge_host": "localhost"})
        except SystemExit as err:
            assert "old-judge" in str(err)
        else:
            raise AssertionError("a legacy identity with another judge_name must be refused")
        ident = {"judge_name": "old-judge", "judge_model": "m", "judge_provider": None, "judge_host": "localhost"}
        tc.check_judge_identity(tmp, ident)
        assert json.loads((Path(tmp) / "judge_identity.json").read_text())["identity"] == ident


def test_setup_errors_exit_78_not_1():
    """Review fix: every setup check of train_cp.py (SystemExit with a message) and a command-line error exit with
    78, which scripts/run_train_resumable.sh does not restart."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "bad.yaml"
        cfg.write_text("judge_modle: typo\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert tc.main(["--config", str(cfg)]) == 78
        assert "unknown keys" in err.getvalue() and "judge_modle" in err.getvalue()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert tc.main(["--max_steps", "many"]) == 78
        assert "FATAL (exit 78)" in err.getvalue()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tc.main(["--help"])
        except SystemExit as e:
            assert e.code == 0
        else:
            raise AssertionError("--help must still exit 0")


def test_grader_is_waited_for_before_the_response_server():
    order = []

    class Ordered(FakeClient):
        def wait_until_ready(self, *a, **k):
            order.append(self.kind)

    with tempfile.TemporaryDirectory() as tmp:
        with patched(stop_at_trainer=True):
            clients.ChatClient = Ordered
            tc.main(tiny_argv(tmp))
    assert order[:2] == ["judge", "resp"], order


def test_probe_groups_merge_a_last_group_of_one():
    assert tc.probe_groups(16, 8) == [(0, 8), (8, 16)]
    assert tc.probe_groups(15, 8) == [(0, 8), (8, 15)]
    assert tc.probe_groups(9, 8) == [(0, 9)]  # a dropped probe left a group of one: merged
    assert tc.probe_groups(1, 8) == [] and tc.probe_groups(0, 8) == []
    assert tc.probe_groups(3, 3) == [(0, 3)]


def test_livecheck_builds_the_grader_through_train_cp():
    sys.path.insert(0, str(ROOT / "scripts"))
    import livecheck_common as lc

    with tempfile.TemporaryDirectory() as tmp:
        args = tc.parse_args(["--config", str(ROOT / "configs" / "cp_small_final.yaml"), "--output_dir",
                              str(Path(tmp) / "o"), "--judge_api_key_file", str(fake_key_file(tmp))])
        saved = clients.read_api_key
        clients.read_api_key = _test_read_api_key
        try:
            raw, cached, meter = lc.build_train_judge(args)
        finally:
            clients.read_api_key = saved
        assert cached.model_label == tc.judge_label(tc.judge_identity(args))
        assert raw.provider == "deepinfra/turbo" and raw.openrouter and raw.usage is meter
        raw.close()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
