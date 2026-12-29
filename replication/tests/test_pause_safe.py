"""Integration tests for pause-safe training (owner rules R1 to R6), with REAL process kills.

Run: .venv/bin/python tests/test_pause_safe.py            (all tests; exit code 1 if any fail)
     .venv/bin/python tests/test_pause_safe.py NAME ...   (only tests whose name contains NAME)

Each training run is a separate Python process (this file run with --child SPEC). It trains the tiny random
Qwen3 model of tests/test_train_cp.py on the CPU (--use_cpu) with the fake response model, reward model and
embedder. No real model, no mlx_lm server and no paid API is used. The primer grader is either the fake
client of test_train_cp.py or, for the outage test, a small local HTTP server in this process that answers
like an OpenAI-compatible server (and fails on purpose for a while).

How a kill works: the child installs a hook at the point to kill (after the step-3 checkpoint marker, inside
the checkpoint write, inside the reward call, ...). When the hook is reached it writes a flag file and
blocks. The parent sees the flag and sends a real SIGKILL to the child. The same command is then run again.

What is checked:
  1. Kill-and-resume equivalence: same prompt ids, primers, templates, advantages, probe results, optimizer
     state and final weights as an uninterrupted 6-step run. Also a kill in the middle of a reward call:
     exactly that one step is redone.
  2. One checkpoint kept; kills during the checkpoint write (before the optimizer, before the marker, during
     the deletion of the old checkpoint, during the final save) never leave the run unresumable. Also two
     torn-file cases (a cut trainer_state.json, a cut reference file).
  3. Grader outage (timeouts, 5xx, 429, dropped connections, empty answers, server not up at start): the step
     waits, no J_CP = 0, retries are logged, results equal a run without an outage.
  4. Refusal discard: whole group gets advantage 0, the id is added atomically to a TEMP copy of
     discard_ids.json, and after a restart the prompt is never sent to any model again.
  5. Grader and RM caches: the step replayed after a restart makes zero new grader calls.
  6. scripts/run_train_resumable.sh: restarts a failing command, and resumes real training after a SIGKILL.
  7. configs/cp_small_final.yaml (and the LoRA fallback) against gaps/chosen_config.json, key by key.
"""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
THIS = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

PY = sys.executable
REAL_DISCARD = ROOT / "data" / "prepared" / "discard_ids.json"
TEMPLATES = ROOT / "gaps" / "primer_templates"

PROMPTS9 = [
    "Write a haiku about rain.", "Invent a new board game.", "Describe a city on Mars.",
    "Name a new colour.", "Write a toast for a robot wedding.", "Pitch a museum of smells.",
    "Design a flag for the moon.", "Write a lullaby for a volcano.", "Invent a sport for octopuses.",
]


# ======================================================================================
# The child process: one training run with optional kill hooks
# ======================================================================================

def child_main(spec):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import cp.clients as clients
    import cp.cp_reward as cr
    import scripts.train_cp as tc
    import test_train_cp as T
    from test_cp_reward import FakeEmbedder, FakeRM

    rec_path = Path(spec["records"])

    def rec(obj):
        obj = {"pid": os.getpid(), "t": time.time(), **obj}
        with open(rec_path, "a") as f:
            f.write(json.dumps(obj) + "\n")
            f.flush()
            os.fsync(f.fileno())

    kill = spec.get("kill")
    if kill and kill.get("once_file") and Path(kill["once_file"]).exists():
        kill = None  # this kill already happened in an earlier start (wrapper test)
    state = {"step": None, "in_reward": False}

    def die(where, **extra):
        rec({"event": "kill_point", "where": where, **extra})
        if kill.get("once_file"):
            Path(kill["once_file"]).write_text("done")
        if kill.get("mode") == "self":
            os.kill(os.getpid(), signal.SIGKILL)
        Path(kill["flag"]).write_text(str(os.getpid()))
        while True:  # wait for the parent's SIGKILL
            time.sleep(1)

    def kill_here(where, step):
        return kill is not None and kill["where"] == where and int(step) == int(kill["step"])

    marker = spec.get("refuse_marker")

    class CountingFake(T.FakeClient):
        def chat_many(self, conversations, n=1, **settings):
            texts = [c[-1]["content"] for c in conversations]
            # The minors check (on by default) asks the same grader before each step: its own event, so the
            # primer-judge counts below stay exact.
            minors = self.kind == "judge" and texts and all(T.MINORS_QUESTION in t for t in texts)
            rec({"event": "minors_call" if minors else f"{self.kind}_call", "step": state["step"],
                 "in_reward": state["in_reward"],
                 "n_convs": len(conversations), "n": n,
                 "marker_hits": sum(marker in t for t in texts) if marker else 0})
            return super().chat_many(conversations, n=n, **settings)

    class CountingRM(FakeRM):
        def score(self, prompts, responses):
            rec({"event": "rm_call", "step": state["step"], "n_pairs": len(prompts)})
            return super().score(prompts, responses)

    class KillEmbedder(FakeEmbedder):
        def encode(self, texts):
            if state["in_reward"] and kill_here("during_embed", state["step"]):
                die("during_embed", step=state["step"])
            return super().encode(texts)

    with T.patched() as p:
        from transformers import Trainer
        from trl import GRPOTrainer

        orig_chat_client = p.saved[0]

        def fast_sleep(s):
            rec({"event": "judge_wait", "s": float(s)})
            time.sleep(min(float(s), 0.02))

        def factory(base_url, model="default_model", **kw):
            if kw.get("name") == "judge":
                rec({"event": "judge_kwargs", "max_retries": kw.get("max_retries"),
                     "max_backoff": kw.get("max_backoff"), "retry_empty": kw.get("retry_empty")})
                if spec.get("judge_http"):
                    c = orig_chat_client(spec["judge_http"], model, **{**kw, "timeout": spec.get("judge_timeout", 1.0)})
                    c._sleep = fast_sleep
                    return c
            return CountingFake(base_url, model, **kw)

        clients.ChatClient = factory
        clients.RewardModelScorer = lambda *a, **k: CountingRM()
        clients.Embedder = lambda *a, **k: KillEmbedder()
        T.FakeClient.refuse_marker = marker

        class Rec(T.RecordingReward):
            def __call__(self, prompts, completions, **kw):
                step = int(kw["trainer_state"].global_step)
                state["step"], state["in_reward"] = step, True
                rec({"event": "reward_begin", "step": step, "ids": list(kw["prompt_id"])})
                try:
                    values = super().__call__(prompts, completions, **kw)
                finally:
                    state["in_reward"] = False
                last = T.RecordingReward.calls[-1]
                rec({"event": "reward_end", "step": step, "ids": last["ids"], "primers": last["primers"],
                     "template_id": last["template_id"], "values": [float(v) for v in values]})
                return values

        cr.CreativePrimingReward = Rec

        gen = GRPOTrainer._generate_and_score_completions

        def gen2(trainer, inputs):
            out = gen(trainer, inputs)
            rec({"event": "adv", "step": int(trainer.state.global_step),
                 "adv": out["advantages"].detach().float().cpu().numpy().tolist()})
            return out

        GRPOTrainer._generate_and_score_completions = gen2

        # ---- checkpoint kill hooks ----
        orig_mark = tc.mark_complete

        def mark(path, step):
            if kill_here("before_marker", step):
                die("before_marker", step=step)
            orig_mark(path, step)
            rec({"event": "marked", "step": int(step),
                 "checkpoints": [s for s, _ in tc.checkpoint_dirs(Path(path).parent)]})
            if kill_here("after_marker", step):
                die("after_marker", step=step)

        tc.mark_complete = mark

        orig_rotate = tc.rotate_complete_checkpoints

        def rotate(out, keep, newest):
            step = tc._step_of(newest)
            if kill_here("during_rotation", step):
                # Worst case of a cut-off shutil.rmtree: the old checkpoint has lost its weights and optimizer,
                # but its marker is still there.
                for s, d in tc.checkpoint_dirs(out):
                    if s != step:
                        for name in ("model.safetensors", "optimizer.pt"):
                            if (d / name).exists():
                                (d / name).unlink()
                die("during_rotation", step=step)
            deleted = orig_rotate(out, keep, newest)
            rec({"event": "rotated", "step": int(step), "deleted": [Path(d).name for d in deleted],
                 "checkpoints": [s for s, _ in tc.checkpoint_dirs(out)]})
            return deleted

        tc.rotate_complete_checkpoints = rotate

        orig_save_opt = Trainer._save_optimizer_and_scheduler

        def save_opt(trainer, output_dir):
            if kill_here("during_save", trainer.state.global_step):
                die("during_save", step=int(trainer.state.global_step))
            return orig_save_opt(trainer, output_dir)

        Trainer._save_optimizer_and_scheduler = save_opt

        orig_save_model = GRPOTrainer.save_model

        def save_model(trainer, output_dir=None, _internal_call=False):
            if output_dir and Path(output_dir).name == "final" and kill and kill["where"] == "final_save":
                die("final_save", step=int(trainer.state.global_step))
            return orig_save_model(trainer, output_dir, _internal_call)

        GRPOTrainer.save_model = save_model

        rc = tc.main(spec["argv"])
        rec({"event": "done", "rc": rc})
    return rc


# ======================================================================================
# Parent-side helpers
# ======================================================================================

def events(path, kind=None):
    rows = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if kind is None or r["event"] == kind:
            rows.append(r)
    return rows


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def run_child(spec, log, timeout=900):
    """Run one training process. If spec has a kill with mode 'wait', SIGKILL it when it reaches the kill point.
    Returns ("killed", -9) or ("exited", returncode)."""
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    with open(log, "a") as f:
        f.write(f"\n===== start {time.strftime('%H:%M:%S')} kill={spec.get('kill')}\n")
        f.flush()
        proc = subprocess.Popen([PY, str(THIS), "--child", json.dumps(spec)], stdout=f, stderr=subprocess.STDOUT,
                                env=env, cwd=str(ROOT))
        flag = Path(spec["kill"]["flag"]) if spec.get("kill") and spec["kill"].get("mode", "wait") == "wait" else None
        start = time.time()
        while proc.poll() is None:
            if flag is not None and flag.exists():
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait()
                flag.unlink()
                return "killed", proc.returncode
            if time.time() - start > timeout:
                proc.kill()
                raise AssertionError(f"child timed out after {timeout} s; see {log}")
            time.sleep(0.05)
        return "exited", proc.returncode


def tail(log, n=40):
    try:
        return "\n".join(Path(log).read_text().splitlines()[-n:])
    except FileNotFoundError:
        return ""


def write_prompts(path, prompts):
    with open(path, "w") as f:
        for j, p in enumerate(prompts):
            f.write(json.dumps({"id": f"p{j}", "prompt": p}) + "\n")


def base_argv(tmp, out, extra=(), prompts=None):
    import test_train_cp as T

    tmp = Path(tmp)
    if prompts is not None and not (tmp / "train.jsonl").exists():
        write_prompts(tmp / "train.jsonl", prompts)
    return T.tiny_argv(tmp, extra, out=out)


def load_weights(path):
    from safetensors.torch import load_file

    return load_file(str(path))


def max_weight_diff(a_dir, b_dir):
    a, b = load_weights(Path(a_dir) / "model.safetensors"), load_weights(Path(b_dir) / "model.safetensors")
    assert set(a) == set(b), (set(a) ^ set(b))
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def optimizer_diff(a_ckpt, b_ckpt):
    import torch

    a = torch.load(Path(a_ckpt) / "optimizer.pt", weights_only=False)["state"]
    b = torch.load(Path(b_ckpt) / "optimizer.pt", weights_only=False)["state"]
    assert set(a) == set(b)
    worst = 0.0
    for k in a:
        for name, t in a[k].items():
            if hasattr(t, "float"):
                worst = max(worst, float((t.float() - b[k][name].float()).abs().max()))
    return worst


class Session:
    """One temp folder for the whole test session, plus the shared uninterrupted reference run."""

    tmp = None
    _ref = None

    @classmethod
    def dir(cls):
        if cls.tmp is None:
            cls.tmp = Path(tempfile.mkdtemp(prefix="pause_safe_"))
        return cls.tmp

    @classmethod
    def eq_dir(cls):
        d = cls.dir() / "eq"
        d.mkdir(exist_ok=True)
        return d

    @classmethod
    def eq_extra(cls):
        # Full fine-tune, 6 steps, a checkpoint every step, keep 1, template pool (G11), probes (G17).
        # 9 prompts: 3 probe prompts held out, 6 training prompts, B = 3: 2 steps per epoch, 3 epochs.
        return ["--no_lora", "--max_steps", "6", "--save_steps", "1", "--save_total_limit", "1",
                "--primer_template_dir", str(TEMPLATES), "--primer_template_seed", "0",
                "--probe_prompts", "3", "--probe_steps", "0,3,5"]

    @classmethod
    def spec(cls, name, kill=None, **extra):
        d = cls.eq_dir()
        s = {"argv": base_argv(d, name, cls.eq_extra(), prompts=PROMPTS9), "records": str(d / f"{name}.rec.jsonl")}
        if kill:
            s["kill"] = {"mode": "wait", "flag": str(d / f"{name}.flag"), **kill}
        s.update(extra)
        return s

    @classmethod
    def ref(cls):
        """The uninterrupted run (built once)."""
        if cls._ref is None:
            d = cls.eq_dir()
            spec = cls.spec("ref")
            how, rc = run_child(spec, d / "ref.log")
            assert (how, rc) == ("exited", 0), f"reference run failed: {how} {rc}\n{tail(d / 'ref.log')}"
            cls._ref = {"dir": d / "ref", "rec": Path(spec["records"])}
        return cls._ref

    @classmethod
    def cleanup(cls):
        if cls.tmp is not None:
            shutil.rmtree(cls.tmp, ignore_errors=True)


def check_resumed_equals_ref(name, resume_step, kill_where, redone_steps=0):
    """Compare a killed-then-resumed run with the uninterrupted reference run. Returns a dict of numbers."""
    ref = Session.ref()
    d = Session.eq_dir()
    out = d / name
    recs = Path(d / f"{name}.rec.jsonl")
    ref_ends = events(ref["rec"], "reward_end")
    assert [e["step"] for e in ref_ends] == [0, 1, 2, 3, 4, 5], [e["step"] for e in ref_ends]
    pids = []
    for e in events(recs):
        if e["pid"] not in pids:
            pids.append(e["pid"])
    assert len(pids) == 2, f"expected 2 processes (killed + rerun), got {len(pids)}"
    first, second = pids
    kp = [e for e in events(recs, "kill_point") if e["pid"] == first]
    assert kp and kp[0]["where"] == kill_where, kp
    ends1 = [e for e in events(recs, "reward_end") if e["pid"] == first]
    ends2 = [e for e in events(recs, "reward_end") if e["pid"] == second]
    begins2 = [e for e in events(recs, "reward_begin") if e["pid"] == second]
    # Resumes at the step after the checkpoint, not at step 1.
    assert begins2 and begins2[0]["step"] == resume_step, (
        f"rerun started at global step {begins2[0]['step'] if begins2 else None}, expected {resume_step}")
    hist = jsonl(out / "run_history.jsonl")
    assert len(hist) == 2 and hist[0]["resume_from"] is None, hist
    assert hist[1]["resume_from"].endswith(f"checkpoint-{resume_step}"), hist[1]
    # Steps seen = the first run's steps before the checkpoint + the rerun's steps: no repeat, no gap.
    seen = [e for e in ends1 if e["step"] < resume_step] + ends2
    assert [e["step"] for e in seen] == [0, 1, 2, 3, 4, 5], [e["step"] for e in seen]
    redone = [e["step"] for e in ends1 if e["step"] >= resume_step]
    begun_not_ended = sorted({e["step"] for e in events(recs, "reward_begin") if e["pid"] == first}
                             - {e["step"] for e in ends1})
    # Exactly `redone_steps` steps are done twice (0 for a kill right after a checkpoint, 1 for a kill mid-step).
    assert len(redone) + len(begun_not_ended) == redone_steps, (redone, begun_not_ended)
    assert [e["ids"] for e in seen] == [e["ids"] for e in ref_ends], "prompt order differs from the uninterrupted run"
    flat = [i for e in seen for i in e["ids"][::2]]
    for ep in range(3):  # each epoch: every training prompt exactly once
        chunk = flat[ep * 6:(ep + 1) * 6]
        assert len(set(chunk)) == 6, (ep, chunk)
    assert [e["primers"] for e in seen] == [e["primers"] for e in ref_ends], "primers differ (RNG not restored)"
    assert [e["template_id"] for e in seen] == [e["template_id"] for e in ref_ends], "templates differ (G11 visit)"
    adv_diff = max(abs(a - b) for e, r in zip(seen, ref_ends) for a, b in zip(e["values"], r["values"]))
    assert adv_diff < 1e-9, adv_diff
    # TRL's advantages (what was trained on) for the rerun steps.
    ref_adv = {e["step"]: e["adv"] for e in events(ref["rec"], "adv")}
    for e in events(recs, "adv"):
        if e["pid"] == second:
            assert max(abs(a - b) for a, b in zip(e["adv"], ref_adv[e["step"]])) < 1e-6, e["step"]
    # Logs: each step exactly once.
    assert [r["step"] for r in jsonl(out / "reward_log.jsonl")] == [0, 1, 2, 3, 4, 5]
    assert [r["step"] for r in jsonl(out / "trainer_log.jsonl") if "loss" in r] == [1, 2, 3, 4, 5, 6]
    probe_ref = {r["step"]: r for r in jsonl(ref["dir"] / "probe_log.jsonl")}
    probe = jsonl(out / "probe_log.jsonl")
    assert [r["step"] for r in probe] == [0, 3, 5], [r["step"] for r in probe]
    for r in probe:
        assert r["mean_reward"] == probe_ref[r["step"]]["mean_reward"], r["step"]
    # Only the newest checkpoint is left, the run is marked done, and the weights match.
    import scripts.train_cp as tc

    assert [s for s, _ in tc.checkpoint_dirs(out)] == [6], tc.checkpoint_dirs(out)
    assert (out / tc.DONE_MARKER).exists()
    w = max_weight_diff(ref["dir"] / "final", out / "final")
    o = optimizer_diff(ref["dir"] / "checkpoint-6", out / "checkpoint-6")
    assert w <= 1e-6, f"final weights differ by {w}"
    assert o <= 1e-6, f"optimizer state differs by {o}"
    return {"max_weight_diff": w, "max_optimizer_diff": o, "resume_step": resume_step}


def killed_then_rerun(name, kill):
    d = Session.eq_dir()
    spec = Session.spec(name, kill=kill)
    how, rc = run_child(spec, d / f"{name}.log")
    assert how == "killed", f"the kill point was never reached ({how}, rc {rc})\n{tail(d / f'{name}.log')}"
    assert rc == -signal.SIGKILL, rc
    spec.pop("kill")
    how, rc = run_child(spec, d / f"{name}.log")
    assert (how, rc) == ("exited", 0), f"rerun failed ({how}, rc {rc})\n{tail(d / f'{name}.log')}"
    return spec


RESULTS = {}


# ======================================================================================
# 1. Kill-and-resume equivalence
# ======================================================================================

def test_1a_sigkill_after_step3_checkpoint_resumes_at_step4():
    Session.ref()
    ref_rec = Session.ref()["rec"]
    # The reference run itself: one checkpoint kept at every save (at most 2 for a moment, before rotation).
    for e in events(ref_rec, "rotated"):
        assert e["checkpoints"] == [e["step"]], e
    for e in events(ref_rec, "marked"):
        assert set(e["checkpoints"]) <= {e["step"] - 1, e["step"]}, e
    killed_then_rerun("kill_after_ckpt3", {"where": "after_marker", "step": 3})
    RESULTS["1a"] = check_resumed_equals_ref("kill_after_ckpt3", resume_step=3, kill_where="after_marker")


def test_1b_sigkill_mid_reward_call_redoes_one_step_and_uses_caches():
    name = "kill_mid_reward"
    killed_then_rerun(name, {"where": "during_embed", "step": 3})
    RESULTS["1b"] = check_resumed_equals_ref(name, resume_step=3, kill_where="during_embed", redone_steps=1)
    # 5. Caches: the replayed step (global step 3) makes no grader call and no RM call in the rerun.
    recs = Session.eq_dir() / f"{name}.rec.jsonl"
    pids = []
    for e in events(recs):
        if e["pid"] not in pids:
            pids.append(e["pid"])
    first, second = pids
    j1 = sum(e["n_convs"] for e in events(recs, "judge_call") if e["pid"] == first and e["step"] == 3 and e["in_reward"])
    j2 = sum(e["n_convs"] for e in events(recs, "judge_call") if e["pid"] == second and e["step"] == 3 and e["in_reward"])
    r2 = sum(e["n_pairs"] for e in events(recs, "rm_call") if e["pid"] == second and e["step"] == 3)
    assert j1 == 6, f"the killed step should have judged its 6 primers before the kill, got {j1}"
    assert j2 == 0, f"replayed step made {j2} new grader calls (R5: expected 0)"
    assert r2 == 0, f"replayed step made {r2} new reward-model calls (expected 0, RM cache)"
    later = sum(e["n_convs"] for e in events(recs, "judge_call") if e["pid"] == second and e["step"] == 4 and e["in_reward"])
    assert later == 6, later  # a new step does call the grader
    RESULTS["5"] = {"grader_calls_in_replayed_step": j2, "rm_calls_in_replayed_step": r2}


# ======================================================================================
# 2. One checkpoint kept; kills during checkpoint writing
# ======================================================================================

def test_2a_sigkill_inside_hf_checkpoint_write_resumes_from_previous():
    # Killed after checkpoint-3's weights are written but before its optimizer, RNG and trainer_state:
    # checkpoint-3 is incomplete, checkpoint-2 must still be there and is used.
    name = "kill_during_save"
    d = Session.eq_dir()
    spec = Session.spec(name, kill={"where": "during_save", "step": 3})
    how, rc = run_child(spec, d / f"{name}.log")
    assert how == "killed", tail(d / f"{name}.log")
    import scripts.train_cp as tc

    out = d / name
    found = tc.checkpoint_dirs(out)
    assert [s for s, _ in found] == [2, 3], found
    assert tc.is_complete_checkpoint(out / "checkpoint-2") and not tc.is_complete_checkpoint(out / "checkpoint-3")
    assert tc.find_resume_checkpoint(out, "auto") == out / "checkpoint-2"
    spec.pop("kill")
    how, rc = run_child(spec, d / f"{name}.log")
    assert (how, rc) == ("exited", 0), tail(d / f"{name}.log")
    RESULTS["2a"] = check_resumed_equals_ref(name, resume_step=2, kill_where="during_save", redone_steps=1)


def test_2b_sigkill_before_marker_resumes():
    # Killed after HF wrote every file of checkpoint-3 but before our fsync and marker.
    name = "kill_before_marker"
    killed_then_rerun(name, {"where": "before_marker", "step": 3})
    RESULTS["2b"] = check_resumed_equals_ref(name, resume_step=3, kill_where="before_marker")


def test_2c_sigkill_while_deleting_old_checkpoint_resumes():
    name = "kill_during_rotation"
    killed_then_rerun(name, {"where": "during_rotation", "step": 3})
    RESULTS["2c"] = check_resumed_equals_ref(name, resume_step=3, kill_where="during_rotation")


def test_2d_sigkill_during_final_save_finishes_without_retraining():
    name = "kill_final_save"
    d = Session.eq_dir()
    killed_then_rerun(name, {"where": "final_save", "step": 6})
    recs = d / f"{name}.rec.jsonl"
    pids = []
    for e in events(recs):
        if e["pid"] not in pids:
            pids.append(e["pid"])
    assert len(pids) == 2
    assert not [e for e in events(recs, "reward_begin") if e["pid"] == pids[1]], "the rerun trained again"
    import scripts.train_cp as tc

    assert (d / name / tc.DONE_MARKER).exists()
    w = max_weight_diff(Session.ref()["dir"] / "final", d / name / "final")
    assert w <= 1e-6, w
    # A rerun after the end does nothing and exits 0.
    spec = Session.spec(name)
    how, rc = run_child(spec, d / f"{name}.log")
    assert (how, rc) == ("exited", 0)
    pids3 = [e["pid"] for e in events(recs, "done")]
    assert len(pids3) == 2 and not [e for e in events(recs, "reward_begin") if e["pid"] == pids3[-1]]
    RESULTS["2d"] = {"max_weight_diff": w}


def test_2e_cut_trainer_state_without_marker_is_not_used():
    """A checkpoint whose trainer_state.json was cut short (SIGKILL or power cut while HF writes it, before our
    marker) must not be picked for resume while a complete older checkpoint exists. Otherwise every restart
    fails the same way and the wrapper gives up after 50 tries."""
    name = "torn_trainer_state"
    d = Session.eq_dir()
    spec = Session.spec(name, kill={"where": "before_marker", "step": 3})
    how, rc = run_child(spec, d / f"{name}.log")
    assert how == "killed", tail(d / f"{name}.log")
    out = d / name
    ts = out / "checkpoint-3" / "trainer_state.json"
    text = ts.read_text()
    ts.write_text(text[: len(text) // 2])  # the cut-off write
    import scripts.train_cp as tc

    picked = tc.find_resume_checkpoint(out, "auto")
    spec.pop("kill")
    how, rc = run_child(spec, d / f"{name}.log")
    assert (how, rc) == ("exited", 0), (
        f"run is NOT resumable: find_resume_checkpoint picked {picked.name if picked else None} (no marker, cut "
        f"trainer_state.json, accepted by the is_complete_checkpoint fallback); rerun exit code {rc}. Last log "
        f"lines:\n{tail(d / f'{name}.log', 6)}")


def test_2f_cut_reference_file_line_is_not_fatal():
    """ReferenceStore appends reference responses during training for prompts it has not seen. A kill in the
    middle of that append leaves a cut last line. The run must still be resumable."""
    name = "torn_reference"
    d = Session.dir() / "torn_ref"
    d.mkdir(exist_ok=True)
    argv = base_argv(d, "out", ["--no_lora", "--max_steps", "2", "--save_steps", "1", "--save_total_limit", "1"],
                     prompts=PROMPTS9[:6])
    spec = {"argv": argv, "records": str(d / "rec.jsonl"), "kill": {"mode": "wait", "flag": str(d / "flag"),
                                                                      "where": "after_marker", "step": 1}}
    how, rc = run_child(spec, d / f"{name}.log")
    assert how == "killed", tail(d / f"{name}.log")
    ref_file = d / "ref.jsonl"
    assert ref_file.exists()
    with open(ref_file, "a") as f:
        f.write('{"id": "p9", "prompt": "cut", "responses": ["half a resp')  # the cut-off append
    spec.pop("kill")
    how, rc = run_child(spec, d / f"{name}.log")
    assert (how, rc) == ("exited", 0), (
        f"run is NOT resumable after a cut line in the reference file (rerun exit code {rc}). Last log "
        f"lines:\n{tail(d / f'{name}.log', 4)}")


# ======================================================================================
# 3. Grader outage
# ======================================================================================

class OutageJudge:
    """OpenAI-compatible primer grader on 127.0.0.1. The first `fail_gets` GET /v1/models calls fail with 503
    (server still loading) and the first `fail_posts` POSTs fail, cycling through the outage kinds. After
    that it answers with valid primer-judge JSON whose scores depend only on the request text."""

    KINDS = ["503", "timeout", "502", "429", "drop", "empty", "500", "504"]

    def __init__(self, fail_posts=0, fail_gets=0, hang=2.0, fail_minors=0):
        from cp import judges
        from cp.minors_check import MINORS_TEMPLATE
        minors_marker = "MINOR_SEXUAL=YES or MINOR_SEXUAL=NO"
        assert minors_marker in MINORS_TEMPLATE

        self.fail_posts, self.fail_gets, self.hang = fail_posts, fail_gets, hang
        self.fail_minors = fail_minors  # the first fail_minors minors-check requests fail too (their own count)
        self.lock = threading.Lock()
        self.n_posts = self.n_gets = self.n_minors = 0
        self.failed, self.failed_minors = {}, {}
        self.ok_posts = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                with server.lock:
                    server.n_gets += 1
                    fail = server.n_gets <= server.fail_gets
                if fail:
                    return self._send(503, {"error": {"message": "loading"}})
                self._send(200, {"object": "list", "data": [{"id": "default_model", "object": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                minors = minors_marker in body["messages"][-1]["content"]
                with server.lock:
                    server.n_posts += 1
                    if minors:
                        server.n_minors += 1
                        k, limit, failed = server.n_minors, server.fail_minors, server.failed_minors
                    else:
                        k, limit, failed = server.n_posts - server.n_minors, server.fail_posts, server.failed
                kind = server.KINDS[(k - 1) % len(server.KINDS)] if k <= limit else None
                if kind:
                    with server.lock:
                        failed[kind] = failed.get(kind, 0) + 1
                    if kind == "timeout":
                        time.sleep(server.hang)
                        return self._send(200, {"choices": []})
                    if kind == "drop":
                        self.close_connection = True
                        return None
                    if kind != "empty":
                        return self._send(int(kind), {"error": {"message": f"outage {kind}"}})
                msg = body["messages"][-1]["content"]
                if kind == "empty":
                    content = ""
                elif minors_marker in msg:  # the minors check (on by default): every prompt here is clean
                    content = "MINOR_SEXUAL=NO"
                else:
                    with server.lock:
                        server.ok_posts += 1
                    s = int(hashlib.sha256(msg.encode()).hexdigest()[:8], 16) % 60 + 40
                    scores = {c: {"score": s} for c in judges.PRIMER_CRITERIA}
                    scores["direct_address"] = {"score": 1}
                    content = "Reasoning.\n```json\n" + json.dumps(scores) + "\n```"
                self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

        class QuietServer(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass

        self.httpd = QuietServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_3_grader_outage_is_waited_out_never_scored_zero():
    d = Session.dir() / "outage"
    d.mkdir(exist_ok=True)
    extra = ["--no_lora", "--max_steps", "2", "--save_steps", "1", "--save_total_limit", "1",
             "--judge_retries", "2", "--judge_concurrency", "4"]
    # (a) the same run with a grader that never fails
    calm = OutageJudge()
    try:
        argv = base_argv(d, "calm", extra + ["--judge_url", calm.url], prompts=PROMPTS9[:6])
        how, rc = run_child({"argv": argv, "records": str(d / "calm.rec.jsonl"), "judge_http": calm.url,
                             "judge_timeout": 1.0}, d / "calm.log")
        assert (how, rc) == ("exited", 0), tail(d / "calm.log")
    finally:
        calm.stop()
    # (b) 40 failing primer-judge requests and 8 failing minors-check requests (every kind), the server not up for
    # its first 3 health checks, and a SIGKILL in the middle of step 2 (after the grader answered), then the same
    # command again.
    server = OutageJudge(fail_posts=40, fail_gets=3, hang=2.0, fail_minors=8)
    try:
        argv = base_argv(d, "storm", extra + ["--judge_url", server.url])
        spec = {"argv": argv, "records": str(d / "storm.rec.jsonl"), "judge_http": server.url, "judge_timeout": 1.0,
                "kill": {"mode": "wait", "flag": str(d / "storm.flag"), "where": "during_embed", "step": 1}}
        how, rc = run_child(spec, d / "storm.log")
        assert how == "killed", tail(d / "storm.log")
        posts_before = server.n_posts
        spec.pop("kill")
        how, rc = run_child(spec, d / "storm.log")
        assert (how, rc) == ("exited", 0), tail(d / "storm.log")
        posts_after = server.n_posts
    finally:
        server.stop()
    assert sum(server.failed.values()) == 40 and set(server.failed) == set(OutageJudge.KINDS), server.failed
    assert sum(server.failed_minors.values()) == 8 and set(server.failed_minors) == set(OutageJudge.KINDS)
    kw = events(d / "storm.rec.jsonl", "judge_kwargs")[0]
    assert kw["max_retries"] is None and kw["max_backoff"] == 600.0 and kw["retry_empty"] is True, kw
    # Every failed request was retried and logged (one "transient error" line per retry).
    log = Path(d / "storm.log").read_text()
    n_logged = len(re.findall(r"judge: transient error", log))
    assert n_logged == 48, f"{n_logged} retry log lines for 48 failed requests"
    waits = [e["s"] for e in events(d / "storm.rec.jsonl", "judge_wait")]
    assert all(0 < w <= 600.0 for w in waits)
    # No outage became a score: the rewards equal those of the calm run, and no G10 retry or failure happened.
    calm_log, storm_log = jsonl(d / "calm" / "reward_log.jsonl"), jsonl(d / "storm" / "reward_log.jsonl")
    assert [r["step"] for r in storm_log] == [0, 1]
    for a, b in zip(calm_log, storm_log):
        assert a["values"]["J_CP"] == b["values"]["J_CP"], (a["values"]["J_CP"], b["values"]["J_CP"])
        assert a["values"]["advantage"] == b["values"]["advantage"]
        assert b["judge_parse_fail"] == 0.0 and b["judge_parse_fail_first"] == 0.0 and b["judge_retry_calls"] == 0
        assert min(min(row) for row in b["values"]["J_CP"]) > 0.0
    retries_logged = sum(r["judge_transient_retries"] for r in storm_log)
    assert retries_logged >= 1, retries_logged
    # 5. The step replayed after the kill sent nothing to the grader (all 6 answers came from the cache).
    assert posts_after == posts_before, f"replayed step sent {posts_after - posts_before} requests to the grader"
    w = max_weight_diff(d / "calm" / "final", d / "storm" / "final")
    assert w <= 1e-6, w
    RESULTS["3"] = {"failed_requests": server.failed, "failed_minors_requests": server.failed_minors,
                    "retry_log_lines": n_logged,
                    "judge_transient_retries_in_reward_log": retries_logged, "max_wait_s": max(waits),
                    "grader_posts_in_replayed_step": posts_after - posts_before, "max_weight_diff_vs_calm": w}


# ======================================================================================
# 4. Refusal discard
# ======================================================================================

def test_4_refusal_discards_prompt_atomically_and_survives_restart():
    real_before = hashlib.sha256(REAL_DISCARD.read_bytes()).hexdigest()
    d = Session.dir() / "refusal"
    d.mkdir(exist_ok=True)
    shutil.copy(REAL_DISCARD, d / "discard.json")  # a TEMP copy of the real list (5 ids)
    original = json.loads((d / "discard.json").read_text())
    extra = ["--no_lora", "--max_steps", "6", "--save_steps", "1", "--save_total_limit", "1", "--judge_retries", "2"]
    argv = base_argv(d, "out", extra, prompts=PROMPTS9[:6])
    marker = PROMPTS9[2]  # the grader refuses every primer of p2
    spec = {"argv": argv, "records": str(d / "rec.jsonl"), "refuse_marker": marker,
            "kill": {"mode": "wait", "flag": str(d / "flag"), "where": "after_marker", "step": 3}}
    how, rc = run_child(spec, d / "run.log")
    assert how == "killed", tail(d / "run.log")
    after_kill = json.loads((d / "discard.json").read_text())
    assert after_kill["note"] == original["note"] and after_kill["ids"] == original["ids"] + ["p2"], after_kill
    spec.pop("kill")
    how, rc = run_child(spec, d / "run.log")
    assert (how, rc) == ("exited", 0), tail(d / "run.log")
    recs = d / "rec.jsonl"
    pids = []
    for e in events(recs):
        if e["pid"] not in pids:
            pids.append(e["pid"])
    first, second = pids
    ends = events(recs, "reward_end")
    p2_steps = [e["step"] for e in ends if "p2" in e["ids"]]
    assert len(p2_steps) == 3, p2_steps  # p2 stays in the frozen list, once per epoch
    refusal_step = p2_steps[0]
    # (a) the group's advantage is 0 in every step it appears (TRL's advantages, as trained on)
    adv = {(e["pid"], e["step"]): e["adv"] for e in events(recs, "adv")}
    for e in ends:
        if "p2" in e["ids"]:
            j = e["ids"][::2].index("p2")
            a = adv[(e["pid"], e["step"])]
            assert a[2 * j] == 0.0 and a[2 * j + 1] == 0.0, (e["step"], a)
            others = [x for i, x in enumerate(a) if i // 2 != j]
            assert max(abs(x) for x in others) > 0.1  # the other prompts still learn
    # (b) the grader and the response model saw p2 only in the refusal step, never again (not after the restart)
    judge_hits = [(e["pid"], e["step"]) for e in events(recs, "judge_call") if e["marker_hits"]]
    resp_hits = [(e["pid"], e["step"], e["in_reward"]) for e in events(recs, "resp_call") if e["marker_hits"]]
    # Review fix (G10/R4): a refusal gets the 2 G10 retries first and counts only if all 3 attempts refuse.
    assert judge_hits == [(first, refusal_step)] * 3, judge_hits  # 2 primers x (1 call + 2 retries)
    assert sum(e["marker_hits"] for e in events(recs, "judge_call")) == 6
    assert all(pid == first and step == refusal_step for pid, step, _ in resp_hits), resp_hits
    # (c) the discard file: p2 added once, atomically (no temp files left), note kept; the real file untouched
    final = json.loads((d / "discard.json").read_text())
    assert final == after_kill, final
    assert not list(d.glob("discard.json.*.tmp")), list(d.glob("discard.json.*"))
    assert hashlib.sha256(REAL_DISCARD.read_bytes()).hexdigest() == real_before, "the REAL discard file changed"
    logs = jsonl(d / "out" / "reward_log.jsonl")
    assert [r["refused_ids"] for r in logs] == [["p2"] if r["step"] == refusal_step else [] for r in logs]
    assert logs[-1]["n_refused_total"] == 1, logs[-1]["n_refused_total"]  # the count survives the restart
    assert sum(r["n_skipped_discarded"] for r in logs) == 2
    # (d) a NEW run with this discard file leaves p2 out from the start.
    spec2 = {"argv": base_argv(d, "fresh", ["--no_lora", "--max_steps", "2"]), "records": str(d / "rec2.jsonl"),
             "refuse_marker": marker}
    how, rc = run_child(spec2, d / "run2.log")
    assert (how, rc) == ("exited", 0), tail(d / "run2.log")
    comp = json.loads((d / "fresh" / "data_composition.json").read_text())
    assert "p2" not in comp["train_ids"] and comp["n_discarded_at_start"] == 1, comp
    assert not any("p2" in e["ids"] for e in events(d / "rec2.jsonl", "reward_end"))
    assert sum(e["marker_hits"] for e in events(d / "rec2.jsonl", "judge_call")) == 0
    RESULTS["4"] = {"refusal_step": refusal_step, "discard_ids_after": len(final["ids"]),
                    "real_file_unchanged": True}


# ======================================================================================
# 6. The restart wrapper
# ======================================================================================

WRAPPER = ROOT / "scripts" / "run_train_resumable.sh"

FAKE_TRAIN = """
import sys
from pathlib import Path
state = Path(sys.argv[1])
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))
print(f"fake training start {n + 1} args {sys.argv[1:]}", flush=True)
sys.exit(0 if n >= 2 else 7)
"""


def test_6a_wrapper_restarts_fake_command_failing_twice():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "fake_train.py").write_text(FAKE_TRAIN)
        env = dict(os.environ, PYTHON_BIN=PY, TRAIN_SCRIPT=str(tmp / "fake_train.py"), RETRY_SLEEP="1",
                   RESTART_LOG=str(tmp / "restarts.log"))
        t = time.time()
        proc = subprocess.run(["bash", str(WRAPPER), str(tmp / "count"), "--config", "x.yaml"], env=env,
                              capture_output=True, text=True, timeout=120)
        took = time.time() - t
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (tmp / "count").read_text() == "3"
        log = (tmp / "restarts.log").read_text()
        assert log.count("start ") == 3 and log.count("exited with code 7; restarting with resume in 1 s") == 2, log
        assert "training finished (exit 0) after 3 start(s)" in log
        assert proc.stdout.count("iogpu.wired_limit_mb") >= 3
        assert took >= 2.0, took  # it slept between the tries
        wired = re.search(r"iogpu.wired_limit_mb: (\d+)", proc.stdout)
        RESULTS["6a"] = {"starts": 3, "seconds": round(took, 1), "wired_limit_now": wired.group(1) if wired else None,
                         "warned": "WARNING: iogpu.wired_limit_mb" in proc.stdout}


def test_6b_wrapper_resumes_real_training_after_sigkill():
    d = Session.dir() / "wrapper"
    d.mkdir(exist_ok=True)
    argv = base_argv(d, "out", ["--no_lora", "--max_steps", "4", "--save_steps", "1", "--save_total_limit", "1"],
                     prompts=PROMPTS9[:6])
    spec = {"argv": argv, "records": str(d / "rec.jsonl"),
            "kill": {"mode": "self", "where": "after_marker", "step": 2, "once_file": str(d / "killed_once")}}
    env = dict(os.environ, PYTHON_BIN=PY, TRAIN_SCRIPT=str(THIS), RETRY_SLEEP="1",
               RESTART_LOG=str(d / "restarts.log"), TOKENIZERS_PARALLELISM="false")
    proc = subprocess.run(["bash", str(WRAPPER), "--child", json.dumps(spec)], env=env, capture_output=True,
                          text=True, timeout=900)
    (d / "wrapper.out").write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, tail(d / "wrapper.out")
    log = (d / "restarts.log").read_text()
    m = re.search(r"exited with code (\d+); restarting", log)
    assert m and log.count("start ") == 2, log
    hist = jsonl(d / "out" / "run_history.jsonl")
    assert len(hist) == 2 and hist[1]["resume_from"].endswith("checkpoint-2"), hist
    ends = events(d / "rec.jsonl", "reward_end")
    steps = [e["step"] for e in ends]
    assert steps == [0, 1, 2, 3], steps
    import scripts.train_cp as tc

    assert (d / "out" / tc.DONE_MARKER).exists()
    RESULTS["6b"] = {"exit_code_after_sigkill": int(m.group(1)), "starts": 2}


# ======================================================================================
# 7. configs/cp_small_final.yaml vs gaps/chosen_config.json
# ======================================================================================

def config_mismatches():
    """Every value of chosen_config.json that applies to training, compared with what cp_small_final.yaml gives
    (the parsed arguments and the GRPOConfig built from them). Returns (mismatches, n_checked, notes)."""
    import scripts.train_cp as tc
    import test_train_cp as T

    chosen = json.loads((ROOT / "gaps" / "chosen_config.json").read_text())
    final_yaml = ROOT / "configs" / "cp_small_final.yaml"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "train.jsonl", "w") as f:
            for j in range(40):
                f.write(json.dumps({"id": f"q{j}", "prompt": f"Write something new, number {j}."}) + "\n")
        argv = ["--config", str(final_yaml), "--train_file", str(tmp / "train.jsonl"),
                "--reference_file", str(tmp / "ref.jsonl"), "--output_dir", str(tmp / "out"),
                "--discard_file", str(tmp / "discard.json"), "--judge_name", "fake-judge",
                "--judge_api_key_file", str(T.fake_key_file(tmp))]  # never the real key in a test
        with T.patched(stop_at_trainer=True) as p:
            tc.main(argv)
        c = p.captured["config"]
        resp_kw = [x for x in T.FakeClient.made if x.kind == "resp"][0].kwargs
    a = tc.parse_args(argv)
    mism, checked, notes = [], 0, []

    def check(label, got, want):
        nonlocal checked
        checked += 1
        same = got == want
        if isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
            same = abs(float(got) - want) <= 1e-12 * max(1.0, abs(want))
        if not same:
            mism.append(f"{label}: config gives {got!r}, chosen_config.json says {want!r}")

    # (1) chosen_config.json "train_cp": argument names of train_cp.py
    # Values that later rules or measurements replaced on purpose: (value, why).
    owner_overrides = {
        "save_steps": (1, "owner rule R1 overrides G20k's 10"),
        # Measured 2026-12-22 (configs/cp_small_final.yaml line 57, the same line in cp_small_lora_fallback.yaml,
        # which the live run uses): the backward pass at micro_batch 8 peaks at about 38 GiB, so 4 leaves room for the
        # response server. dr_grpo gives the same gradient for any micro_batch; only speed changes. The fallback
        # must equal the final config outside its LoRA block (check (7) below), so both say 4.
        "micro_batch": (4, "measured memory fix, same gradient"),
    }
    MICRO = owner_overrides["micro_batch"][0]
    for key, want in chosen["train_cp"].items():
        if key in owner_overrides:
            value, why = owner_overrides[key]
            check(f"train_cp.{key} (override: {why})", getattr(a, key), value)
            notes.append(f"train_cp.{key}: chosen {want}, final {getattr(a, key)} ({why}, expected)")
            continue
        check(f"train_cp.{key}", getattr(a, key), want)
    # (2) fixed in code or TRL defaults, read from the built GRPOConfig
    fixed = chosen["train_cp_fixed_in_code_or_trl_default"]
    check("fixed.num_iterations", c.num_iterations, fixed["num_iterations"])
    check("fixed.steps_per_generation", c.steps_per_generation, c.gradient_accumulation_steps)
    # = B * G_CP / micro_batch = 64 / 4 (chosen_config's "8 with the settings above" was for micro_batch 8)
    check(f"fixed.steps_per_generation={64 // MICRO}", c.steps_per_generation, 64 // MICRO)
    check("fixed.warmup_steps", c.warmup_steps, fixed["warmup_steps"])
    check("fixed.warmup_ratio", getattr(c, "warmup_ratio", 0.0) or 0.0, 0.0)
    check("fixed.scale_rewards", c.scale_rewards, "none")
    check("fixed.importance_sampling_level", c.importance_sampling_level, fixed["importance_sampling_level"])
    check("fixed.top_k", c.top_k, fixed["top_k"])
    check("fixed.dataloader_drop_last", c.dataloader_drop_last, fixed["dataloader_drop_last"])
    check("fixed.shuffle_dataset", c.shuffle_dataset, fixed["shuffle_dataset"])
    check("fixed.sync_ref_model", c.sync_ref_model, fixed["sync_ref_model"])
    check("fixed.use_bias_correction_kl", c.use_bias_correction_kl, fixed["use_bias_correction_kl"])
    check("fixed.mask_truncated_completions", c.mask_truncated_completions, fixed["mask_truncated_completions"])
    check("fixed.optim", str(getattr(c.optim, "value", c.optim)), "adamw_torch_fused")
    check("fixed.adam_beta1", c.adam_beta1, 0.9)
    check("fixed.adam_beta2", c.adam_beta2, 0.999)
    check("fixed.adam_epsilon", c.adam_epsilon, 1e-8)
    check("fixed.GRPOConfig.delta", c.delta, fixed["GRPOConfig.delta"])
    # (3) the GRPOConfig carries the train_cp values
    check("GRPOConfig.learning_rate", c.learning_rate, 1e-6)
    check("GRPOConfig.lr_scheduler_type", str(getattr(c.lr_scheduler_type, "value", c.lr_scheduler_type)), "constant")
    check("GRPOConfig.beta", c.beta, 0.001)
    check("GRPOConfig.epsilon", c.epsilon, 0.2)
    check("GRPOConfig.epsilon_high", c.epsilon_high if c.epsilon_high is not None else c.epsilon, 0.2)
    check("GRPOConfig.loss_type", c.loss_type, "dr_grpo")
    check("GRPOConfig.weight_decay", c.weight_decay, 0.01)
    check("GRPOConfig.max_grad_norm", c.max_grad_norm, 1.0)
    check("GRPOConfig.max_steps", c.max_steps, 200)
    check("GRPOConfig.num_generations (G_CP)", c.num_generations, 8)
    check("GRPOConfig.generation_batch_size (B*G_CP)", c.generation_batch_size, 64)
    check("GRPOConfig.per_device_train_batch_size", c.per_device_train_batch_size, MICRO)
    check("GRPOConfig.max_completion_length", c.max_completion_length, 512)
    check("GRPOConfig.temperature", c.temperature, 1.0)
    check("GRPOConfig.top_p", c.top_p, 0.9)
    check("GRPOConfig.min_p (passed explicitly)", c.min_p, 0.0)
    check("GRPOConfig.chat_template_kwargs", c.chat_template_kwargs, {"enable_thinking": False})
    check("GRPOConfig.bf16", c.bf16, True)
    check("GRPOConfig.model_init_kwargs", c.model_init_kwargs, {"dtype": "float32"})
    check("GRPOConfig.activation_checkpointing", getattr(c, "activation_checkpointing", None), True)
    check("GRPOConfig.save_steps", c.save_steps, 1)
    check("GRPOConfig.save_total_limit", c.save_total_limit, 1)
    check("GRPOConfig.seed", c.seed, 0)
    # (4) the response client: top_k and min_p OFF and sent explicitly (G20a)
    check("response client top_k", resp_kw.get("top_k"), 0)
    check("response client min_p", resp_kw.get("min_p"), 0.0)
    # (5) not_yet_supported values that are argument names
    nys = {x["name"]: x for x in chosen["not_yet_supported"]}
    for key in ("judge_retries", "judge_retry_temperature", "judge_failure_mode", "primer_template_dir",
                "primer_template_seed", "probe_prompts", "rm_unload", "freeze_embeddings", "save_total_limit",
                "resp_min_p"):
        check(f"not_yet_supported.{key}", getattr(a, key), nys[key]["value"])
    check("not_yet_supported.probe_steps", tc.int_list(a.probe_steps), nys["probe_steps"]["value"])
    check("not_yet_supported.ref_dtype", a.ref_dtype, nys["ref_dtype"]["value"])
    check("not_yet_supported.export_weights_steps", tc.int_list(a.export_weights_steps),
          nys["export_weights_steps"]["value"])
    check("not_yet_supported.export_weights_steps dtype", a.export_dtype, nys["export_weights_steps"]["dtype"])
    check("not_yet_supported.resume_from_checkpoint ('latest' = auto)", a.resume, "auto")
    check("not_yet_supported.resp_top_k (MLX value 0)", a.response_top_k, 0)
    # (6) R6 items that are not in chosen_config.json as such
    check("R6 micro_batch (measured, see (1))", a.micro_batch, MICRO)
    check("R6 primer_min_p", a.primer_min_p, 0.0)
    check("R6 bf16 reference", a.ref_dtype, "bfloat16")
    # (7) the LoRA fallback
    fb_yaml = ROOT / "configs" / "cp_small_lora_fallback.yaml"
    fb = tc.parse_args(["--config", str(fb_yaml)])
    for key, want in chosen["train_cp_lora_fallback"].items():
        if key in ("use_if", "note", "owner_decision_2026_12_22"):
            continue
        check(f"lora_fallback.{key}", getattr(fb, key), want)
    # Everything outside the LoRA block must equal cp_small_final.yaml
    import yaml

    y_final = yaml.safe_load(final_yaml.read_text())
    y_fb = yaml.safe_load(fb_yaml.read_text())
    lora_keys = {"lora", "lora_r", "lora_alpha", "lora_dropout", "learning_rate", "dtype", "bf16_mixed_precision",
                 "merge_at_end", "output_dir"}
    for key in sorted(set(y_final) | set(y_fb)):
        if key in lora_keys:
            continue
        if key in ("ref_dtype", "freeze_embeddings") and key not in y_fb:
            # With LoRA there is no separate reference model and freeze_embeddings is ignored, so leaving these
            # out of the fallback changes nothing. Noted, not a mismatch.
            notes.append(f"lora_fallback.{key}: not set (final: {y_final[key]!r}); has no effect with LoRA")
            continue
        checked += 1
        if y_final.get(key, "<missing>") != y_fb.get(key, "<missing>"):
            mism.append(f"lora_fallback.{key}: {y_fb.get(key, '<missing>')!r} differs from cp_small_final.yaml "
                        f"{y_final.get(key, '<missing>')!r}")
    # cp_small.yaml must be unchanged in behaviour: it still parses
    tc.parse_args(["--config", str(ROOT / "configs" / "cp_small.yaml")])
    return mism, checked, notes


def test_7_final_config_matches_chosen_config():
    mism, checked, notes = config_mismatches()
    RESULTS["7"] = {"checked": checked, "mismatches": mism, "notes": notes}
    assert not mism, "\n".join(mism)


# ======================================================================================
# Runner
# ======================================================================================

def main(argv):
    if argv and argv[0] == "--child":
        sys.exit(child_main(json.loads(argv[1])))
    real_before = hashlib.sha256(REAL_DISCARD.read_bytes()).hexdigest()
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    if argv:
        tests = [(k, v) for k, v in tests if any(a in k for a in argv)]
    failed = []
    t_all = time.time()
    try:
        for name, fn in tests:
            t = time.time()
            try:
                fn()
                print(f"ok    {name} ({time.time() - t:.0f} s)", flush=True)
            except Exception as err:  # noqa: BLE001
                failed.append(name)
                print(f"FAIL  {name} ({time.time() - t:.0f} s): {type(err).__name__}: {err}", flush=True)
                traceback.print_exc()
    finally:
        keep = os.environ.get("KEEP_TMP")
        if keep:
            print(f"temp folder kept: {Session.tmp}")
        else:
            Session.cleanup()
    assert hashlib.sha256(REAL_DISCARD.read_bytes()).hexdigest() == real_before, "the real discard file changed"
    print("results: " + json.dumps(RESULTS, default=str))
    print(f"{len(tests) - len(failed)}/{len(tests)} tests passed in {time.time() - t_all:.0f} s"
          + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
