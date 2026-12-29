"""Tests for scripts/queue_tools.py (export lookup, merge-once, eval completeness, owner-decision guard, trainer).

Run: .venv/bin/python tests/test_queue_tools.py
CPU only. The merge tests use a fake merge script, plus one real scripts/merge_lora.py run on a tiny RANDOM Qwen3
model (2 layers, hidden 32; only the cached Qwen3-0.6B tokenizer is read), which checks that the float32 merge keeps
the LoRA update that a bf16 merge rounds away.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.queue_tools as qt  # noqa: E402

GOOD_TRAIN = {"lora": True, "lora_r": 64, "lora_alpha": 128, "learning_rate": "1.0e-5", "prompts_per_step": 8,
              "save_steps": 1, "save_total_limit": 1, "dtype": "bfloat16", "minors_check": True, "resume": "auto"}


def write_yaml(path, cfg):
    import yaml

    Path(path).write_text(yaml.safe_dump(cfg))
    return str(path)


def fake_export(d, base="fake/base", payload=b"weights"):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    (d / "adapter_model.safetensors").write_bytes(payload)
    (d / qt.EXPORT_MARKER).write_text("{}")
    return d


FAKE_MERGE = r'''
import sys
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
adapter, out, dtype = sys.argv[1], Path(sys.argv[2]), sys.argv[4]
count = Path(sys.argv[2] + ".count")
count.write_text(str(int(count.read_text()) + 1 if count.exists() else 1))
mode = Path(sys.argv[2] + ".mode").read_text() if Path(sys.argv[2] + ".mode").exists() else "ok"
if mode == "crash":
    sys.exit(1)
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text("{}")
arr = np.zeros((2, 2), dtype=np.float32 if mode == "ok" else np.float16)
save_file({"w": arr}, str(out / "model.safetensors"))
'''


def test_export_dir_and_final_fallback():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp, "run")
        cfg = write_yaml(Path(tmp, "c.yaml"), {**GOOD_TRAIN, "output_dir": str(run), "export_weights_steps": [5]})
        fake_export(run / "export_step_5")
        assert qt.resolve_export(cfg, 5) == run / "export_step_5"
        # an export without its completion marker (cut off by a crash) does not count
        (run / "export_step_7").mkdir()
        try:
            qt.resolve_export(cfg, 7)
            raise AssertionError("an incomplete export was accepted")
        except qt.Fatal as err:
            assert "no complete weight export of step 7" in str(err)
        # the last step without an export: final/ when TRAINING_DONE says the run ended there
        (run / "final").mkdir()
        (run / "final" / "adapter_config.json").write_text("{}")
        (run / qt.DONE_MARKER).write_text(json.dumps({"global_step": 7}))
        assert qt.resolve_export(cfg, 7) == run / "final"
        try:
            qt.resolve_export(cfg, 6)
            raise AssertionError
        except qt.Fatal:
            pass
        # the command line: 78 and a message, never a traceback
        assert qt.main(["export-dir", "--config", cfg, "--step", "9"]) == qt.EXIT_FATAL


def test_merge_runs_once_and_checks_its_output():
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp, "fake_merge.py")
        fake.write_text(FAKE_MERGE)
        adapter = fake_export(Path(tmp, "export_step_5"))
        out = Path(tmp, "merged", "m")
        count = Path(str(out) + ".count")
        kw = dict(python=sys.executable, merge_script=str(fake), min_free_gb=0.0)
        assert qt.merge(adapter, out, **kw) == "merged"
        marker = json.loads((out / qt.MERGE_MARKER).read_text())
        assert marker["dtype"] == "float32" and marker["base_model"] == "fake/base" and len(marker["adapter_sha256"]) == 64
        assert qt.merge(adapter, out, **kw) == "already merged" and count.read_text() == "1"
        # a different adapter (a later export) is merged again
        (adapter / "adapter_model.safetensors").write_bytes(b"other weights")
        assert qt.merge(adapter, out, **kw) == "merged" and count.read_text() == "2"
        marker2 = json.loads((out / qt.MERGE_MARKER).read_text())
        assert marker2["adapter_sha256"] != marker["adapter_sha256"]
        # merge script crash: retryable (exit 1), and no marker update
        (adapter / "adapter_model.safetensors").write_bytes(b"third")
        Path(str(out) + ".mode").write_text("crash")
        try:
            qt.merge(adapter, out, **kw)
            raise AssertionError
        except qt.Retry:
            pass
        assert json.loads((out / qt.MERGE_MARKER).read_text()) == marker2  # the marker still names the last good merge
        # wrong dtype in the output: fatal
        out2 = Path(tmp, "merged", "m2")
        Path(str(out2) + ".mode").write_text("half")
        try:
            qt.merge(adapter, out2, **kw)
            raise AssertionError
        except qt.Fatal as err:
            assert "F16" in str(err) and not (out2 / qt.MERGE_MARKER).exists()


def test_merge_refuses_bad_inputs_and_low_disk():
    with tempfile.TemporaryDirectory() as tmp:
        kw = dict(python=sys.executable, merge_script="/nonexistent")
        no_marker = fake_export(Path(tmp, "export_step_1"))
        (no_marker / qt.EXPORT_MARKER).unlink()
        not_lora = Path(tmp, "full")
        not_lora.mkdir()
        for adapter, words in ((no_marker, "incomplete"), (not_lora, "not a LoRA adapter")):
            try:
                qt.merge(adapter, Path(tmp, "o"), **kw)
                raise AssertionError
            except qt.Fatal as err:
                assert words in str(err)
        ok = fake_export(Path(tmp, "export_step_2"))
        try:
            qt.merge(ok, Path(tmp, "o"), min_free_gb=1e9, **kw)
            raise AssertionError
        except qt.Fatal as err:
            assert "disk is free" in str(err) and "never deletes" in str(err)
        assert qt.main(["merge", str(no_marker), str(Path(tmp, "o"))]) == qt.EXIT_FATAL


def test_real_float32_merge_of_a_tiny_model_keeps_the_lora_update():
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
        cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                          tie_word_embeddings=True)
        torch.manual_seed(0)
        base = Qwen3ForCausalLM(cfg).to(torch.bfloat16)  # the frozen bf16 base, as in training
        base.save_pretrained(tmp / "base")
        tok.save_pretrained(tmp / "base")
        model = get_peft_model(Qwen3ForCausalLM.from_pretrained(tmp / "base", dtype=torch.float32),
                               LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
        with torch.no_grad():  # a small update, about 1e-4 of the weights (the size seen in the live run)
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn_like(p) * 1e-4)
        export = tmp / "export_step_3"
        model.save_pretrained(export)
        tok.save_pretrained(export)
        (export / qt.EXPORT_MARKER).write_text("{}")
        out = tmp / "merged"
        assert qt.merge(export, out, min_free_gb=0.0) == "merged"
        assert qt.safetensors_dtypes(out / "model.safetensors") == {"F32"}
        assert (out / "tokenizer_config.json").exists() and json.loads((out / "config.json").read_text())
        merged = load_file(str(out / "model.safetensors"))
        expect = model.merge_and_unload().state_dict()
        base_w = load_file(str(tmp / "base" / "model.safetensors"))
        key = "model.layers.0.self_attn.q_proj.weight"
        delta = expect[key].float() - base_w[key].float()
        assert delta.abs().max() > 0
        assert torch.allclose(merged[key], expect[key].float(), atol=1e-7)  # W_bf16 + dW, exact in fp32
        kept = ((merged[key] - base_w[key].float()) - delta).norm() / delta.norm()
        assert kept < 1e-3
        # what a bf16 merge would keep: most of the update is rounded away
        lost = ((expect[key].to(torch.bfloat16).float() - base_w[key].float()) - delta).norm() / delta.norm()
        assert lost > 0.5, float(lost)
        assert qt.merge(export, out, min_free_gb=0.0) == "already merged"


def test_check_eval():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp, "r")
        run.mkdir()
        assert qt.check_eval(run, expect=100) == 1  # no summary yet
        (run / "summary.json").write_text("{not json")
        assert qt.check_eval(run, expect=100) == 1
        summary = {"n_prompts": 99, "judge_failures": {"responses_failed": 3, "responses_total": 6336},
                   "judge_cost": {"usd_total": 8.5}}
        (run / "summary.json").write_text(json.dumps(summary))
        assert qt.check_eval(run, expect=100) == 1
        summary["n_prompts"] = 100
        (run / "summary.json").write_text(json.dumps(summary))
        assert qt.check_eval(run, expect=100) == 0
        assert qt.n_eval_prompts() == 100  # the prepared NoveltyBench file (count only)
        assert qt.main(["check-eval", str(run)]) == 0


def test_check_train_config_keeps_the_owner_decisions():
    with tempfile.TemporaryDirectory() as tmp:
        good = write_yaml(Path(tmp, "good.yaml"), {**GOOD_TRAIN, "output_dir": "runs/x"})
        qt.check_train_config(good)
        for change, words in (({"lora": False}, "lora"), ({"learning_rate": 1e-6}, "learning_rate"),
                              ({"prompts_per_step": 256}, "prompts_per_step"), ({"save_steps": 10}, "save_steps"),
                              ({"minors_check": False}, "minors check"), ({"lora_r": 16}, "lora_r")):
            bad = write_yaml(Path(tmp, "bad.yaml"), {**GOOD_TRAIN, "output_dir": "runs/x", **change})
            try:
                qt.check_train_config(bad)
                raise AssertionError(change)
            except qt.Fatal as err:
                assert words in str(err), (change, str(err))
        no_out = write_yaml(Path(tmp, "no_out.yaml"), GOOD_TRAIN)
        assert qt.main(["check-train-config", no_out]) == qt.EXIT_FATAL
        for name in ("cp_small_lora_fallback", "cp_small_lora_nodev", "dgrpo_small_lora", "darling_small_lora"):
            path = ROOT / "configs" / f"{name}.yaml"
            if path.exists():
                qt.check_train_config(str(path))


def test_check_train_config_warns_about_the_bf16_end_merge():
    """Review fix: merge_at_end with LoRA writes a bf16 final_merged that has lost most of the update. A warning (it
    changes nothing in training), not a stop; the queue's own training configs leave it off."""
    import contextlib
    import io

    with tempfile.TemporaryDirectory() as tmp:
        for merge, warned in ((True, True), (False, False)):
            cfg = write_yaml(Path(tmp, "c.yaml"), {**GOOD_TRAIN, "output_dir": "runs/x", "merge_at_end": merge})
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                qt.check_train_config(cfg)
            assert ("merge_at_end is on" in text.getvalue()) == warned, text.getvalue()
            assert text.getvalue().rstrip().endswith(": ok")
        for name in ("cp_small_lora_nodev", "dgrpo_small_lora", "darling_small_lora"):
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                qt.check_train_config(str(ROOT / "configs" / f"{name}.yaml"))
            assert "merge_at_end is on" not in text.getvalue(), (name, text.getvalue())


def _prompts(path, n):
    with open(path, "w") as f:
        for j in range(n):
            f.write(json.dumps({"id": f"q{j}", "prompt": f"Write something new, number {j}."}) + "\n")


def _comp_args(train_file, discard_file):
    from types import SimpleNamespace

    return SimpleNamespace(train_file=str(train_file), discard_file=str(discard_file), limit_prompts=None,
                           probe_prompts=4, prompts_per_step=2, seed=0)


def test_seed_composition_pairs_a_later_run_with_the_live_run():
    """Review fix (problem 1). The live CP run froze its prompt list when the discard list was empty; ids discarded
    since then would make a later run (CP without deviation) build a shorter list, so a completely different epoch
    order and probe set. seed-composition copies the live run's list before the first start, and train_cp.py keeps
    it: same training ids, same epoch order, same probes. The source is only read."""
    import scripts.train_cp as tc

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        train, discard = tmp / "train.jsonl", tmp / "discard.json"
        _prompts(train, 40)
        live = tmp / "runs" / "live"
        live_comp = tc.data_composition(_comp_args(train, discard), live)  # no discard file yet: nothing discarded
        src_bytes = (live / "data_composition.json").read_bytes()
        # the live run's minors check discards two prompts later on
        discard.write_text(json.dumps({"note": "test", "ids": [live_comp["train_ids"][3], live_comp["train_ids"][9]]}))
        # the bug: a run that builds its own list now trains on other prompts in another order
        own = tc.data_composition(_comp_args(train, discard), tmp / "runs" / "own")
        assert len(own["train_ids"]) == len(live_comp["train_ids"]) - 2
        n_live, n_own = len(live_comp["train_ids"]), len(own["train_ids"])
        first_steps = lambda comp, n: [comp["train_ids"][i] for i in tc.epoch_order(n, 0)[:16]]  # noqa: E731
        assert first_steps(own, n_own) != first_steps(live_comp, n_live)
        # the fix
        cfg = write_yaml(tmp / "cp_nodev.yaml", {**GOOD_TRAIN, "output_dir": str(tmp / "runs" / "nodev"),
                                                 "train_file": str(train)})
        assert qt.main(["seed-composition", "--from", str(live), "--config", cfg]) == 0
        seeded = json.loads((tmp / "runs" / "nodev" / "data_composition.json").read_text())
        assert seeded["copied_from"] == str(live / "data_composition.json")
        got = tc.data_composition(_comp_args(train, discard), tmp / "runs" / "nodev")  # what train_cp.py loads
        assert got["train_ids"] == live_comp["train_ids"] and got["probe_ids"] == live_comp["probe_ids"]
        assert first_steps(got, len(got["train_ids"])) == first_steps(live_comp, n_live)
        assert (live / "data_composition.json").read_bytes() == src_bytes  # read only
        # a second call (a queue retry or restart) keeps the frozen copy
        before = (tmp / "runs" / "nodev" / "data_composition.json").read_bytes()
        assert qt.seed_composition(live / "data_composition.json", cfg) == "kept"
        assert (tmp / "runs" / "nodev" / "data_composition.json").read_bytes() == before
        # a run that already froze ANOTHER list is not paired: stop (78) and change nothing
        other = write_yaml(tmp / "cp_other.yaml", {**GOOD_TRAIN, "output_dir": str(tmp / "runs" / "own")})
        own_bytes = (tmp / "runs" / "own" / "data_composition.json").read_bytes()
        assert qt.main(["seed-composition", "--from", str(live), "--config", other]) == qt.EXIT_FATAL
        assert (tmp / "runs" / "own" / "data_composition.json").read_bytes() == own_bytes


def test_seed_composition_refuses_bad_sources():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _prompts(tmp / "train.jsonl", 10)
        cfg = write_yaml(tmp / "c.yaml", {**GOOD_TRAIN, "output_dir": str(tmp / "dest"),
                                          "train_file": str(tmp / "train.jsonl")})
        for name, content, words in (("missing", None, "cannot read it"), ("broken", "{not json", "cannot read it"),
                                     ("wrong", json.dumps({"ids": []}), "not a data_composition.json"),
                                     ("other_file", json.dumps({"train_file": str(tmp / "other.jsonl"),
                                                                "train_ids": ["q1"], "probe_ids": []}),
                                      "was built from")):
            src = tmp / f"{name}.json"
            if content is not None:
                src.write_text(content)
            try:
                qt.seed_composition(src, cfg)
                raise AssertionError(name)
            except qt.Fatal as err:
                assert words in str(err), (name, str(err))
            assert not (tmp / "dest" / "data_composition.json").exists()
        # the command line maps it to exit 78, so the queue stops instead of retrying
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "queue_tools.py"), "seed-composition", "--from",
                              str(tmp / "missing.json"), "--config", cfg], capture_output=True, text=True,
                             cwd=str(ROOT))
        assert out.returncode == qt.EXIT_FATAL and "FATAL (exit 78)" in out.stderr, (out.returncode, out.stderr)


def test_trainer_and_response_server_need():
    with tempfile.TemporaryDirectory() as tmp:
        cp_cfg = write_yaml(Path(tmp, "cp_x.yaml"), {"use_deviation": False})
        assert qt.trainer(cp_cfg) == ROOT / "scripts" / "train_cp.py"
        assert qt.needs_response_server(cp_cfg)  # CP always asks the response model
        dg = write_yaml(Path(tmp, "dgrpo_x.yaml"), {"method": "dgrpo", "use_deviation": True})
        dl = write_yaml(Path(tmp, "darling_x.yaml"), {"method": "darling", "use_deviation": False})
        assert qt.needs_response_server(dg) and not qt.needs_response_server(dl)
        assert qt.main(["needs-response-server", dg]) == 0 and qt.main(["needs-response-server", dl]) == 1
        if (ROOT / "scripts" / "train_baseline.py").exists():
            assert qt.trainer(dg) == ROOT / "scripts" / "train_baseline.py"
        nothing = write_yaml(Path(tmp, "zzz_x.yaml"), {"method": "zzz"})
        saved = qt.BASELINE_TRAINERS
        qt.BASELINE_TRAINERS = ("scripts/no_such_trainer.py",)
        try:
            qt.trainer(nothing)
            raise AssertionError
        except qt.Fatal as err:
            assert "no training script" in str(err)
        finally:
            qt.BASELINE_TRAINERS = saved
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "queue_tools.py"), "trainer", cp_cfg],
                             capture_output=True, text=True, cwd=str(ROOT))
        assert out.returncode == 0 and out.stdout.strip().endswith("scripts/train_cp.py")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
