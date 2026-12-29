"""Tests for scripts/run_train_resumable.sh (owner rule R2) with a fake training script.

Run: .venv/bin/python tests/test_run_train_resumable.py
No model and no server: the "training script" is a few lines of Python that fail a set number of times.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "run_train_resumable.sh"

FAKE_TRAIN = """
import sys
from pathlib import Path
state = Path(sys.argv[1])
fails = int(sys.argv[2])
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))
with open(state.with_suffix(".args"), "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
print(f"fake training start {n + 1}", flush=True)
sys.exit(0 if n >= fails else 3)
"""


def run_wrapper(tmp, fails, max_tries=50):
    tmp = Path(tmp)
    script = tmp / "fake_train.py"
    script.write_text(FAKE_TRAIN)
    env = dict(os.environ, PYTHON_BIN=sys.executable, TRAIN_SCRIPT=str(script), RETRY_SLEEP="0",
               MAX_TRIES=str(max_tries), RESTART_LOG=str(tmp / "restarts.log"), EXPECTED_WIRED_MB="40960")
    proc = subprocess.run(["bash", str(WRAPPER), str(tmp / "count"), str(fails)], env=env,
                          capture_output=True, text=True, timeout=120)
    return proc, tmp


def test_restarts_until_success():
    with tempfile.TemporaryDirectory() as tmp:
        proc, tmp = run_wrapper(tmp, fails=3)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (tmp / "count").read_text() == "4"  # 3 crashes, then the run that finishes
        args = (tmp / "count.args").read_text().splitlines()
        assert len(args) == 4 and len(set(args)) == 1  # the same command every time (resume is automatic)
        log = (tmp / "restarts.log").read_text()
        assert log.count("start ") == 4 and log.count("exited with code 3; restarting") == 3
        assert "training finished (exit 0) after 4 start(s)" in log
        assert proc.stdout.count("iogpu.wired_limit_mb") >= 4  # printed before every start


def test_gives_up_after_max_tries():
    with tempfile.TemporaryDirectory() as tmp:
        proc, tmp = run_wrapper(tmp, fails=100, max_tries=3)
        assert proc.returncode == 1
        assert (tmp / "count").read_text() == "3"
        assert "giving up after 3 starts in a row without progress (3 overall, last exit code 3)" in (
            tmp / "restarts.log").read_text()


FAKE_FATAL = """
import sys
from pathlib import Path
state = Path(sys.argv[1])
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))
print("FATAL (exit 78): judge: the server rejected the request (HTTP 401)", file=sys.stderr, flush=True)
sys.exit(78)
"""


def test_exit_78_is_not_restarted():
    """Exit code 78 (EX_CONFIG: key rejected, unknown model id, missing key file) stops the wrapper at once with 78:
    classify errors transient vs fatal, retry only the transient."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        script = tmp / "fake_train.py"
        script.write_text(FAKE_FATAL)
        env = dict(os.environ, PYTHON_BIN=sys.executable, TRAIN_SCRIPT=str(script), RETRY_SLEEP="0",
                   MAX_TRIES="5", RESTART_LOG=str(tmp / "restarts.log"), EXPECTED_WIRED_MB="40960")
        proc = subprocess.run(["bash", str(WRAPPER), str(tmp / "count")], env=env, capture_output=True, text=True,
                              timeout=120)
        assert proc.returncode == 78, proc.stdout + proc.stderr
        assert (tmp / "count").read_text() == "1"  # started once, never restarted
        log = (tmp / "restarts.log").read_text()
        assert "exit code 78" in log and "not restarting" in log and "restarting with resume" not in log


FAKE_PROGRESS = """
import os, sys
from pathlib import Path
state = Path(sys.argv[1])
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))
if n < 4:  # starts 1-4 each save a new checkpoint step, then crash
    Path(os.environ["CP_PROGRESS_FILE"]).write_text(str(n + 1))
    sys.exit(3)
sys.exit(0)
"""


def test_progress_resets_the_try_count():
    """GAP: G20k (review fix). 4 crashes that each made progress do not use up MAX_TRIES=2."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        script = tmp / "fake_train.py"
        script.write_text(FAKE_PROGRESS)
        base = dict(os.environ, PYTHON_BIN=sys.executable, TRAIN_SCRIPT=str(script), RETRY_SLEEP="0",
                    MAX_TRIES="2", RESTART_LOG=str(tmp / "restarts.log"), EXPECTED_WIRED_MB="40960")
        proc = subprocess.run(["bash", str(WRAPPER), str(tmp / "count")], env=base, capture_output=True, text=True,
                              timeout=120)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        log = (tmp / "restarts.log").read_text()
        assert log.count("made progress") == 4 and "after 5 start(s)" in log, log
        # RESET_ON_PROGRESS=0: the plain total count, so it gives up after 2 starts
        (tmp / "count").unlink()
        proc = subprocess.run(["bash", str(WRAPPER), str(tmp / "count")], env=dict(base, RESET_ON_PROGRESS="0"),
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 1 and (tmp / "count").read_text() == "2"


def test_warns_when_wired_limit_is_not_raised():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        script = tmp / "fake_train.py"
        script.write_text(FAKE_TRAIN)
        env = dict(os.environ, PYTHON_BIN=sys.executable, TRAIN_SCRIPT=str(script), RETRY_SLEEP="0",
                   RESTART_LOG=str(tmp / "restarts.log"), EXPECTED_WIRED_MB="123")  # never the real value
        proc = subprocess.run(["bash", str(WRAPPER), str(tmp / "count"), "0"], env=env, capture_output=True,
                              text=True, timeout=60)
        assert proc.returncode == 0  # it still runs
        assert "WARNING: iogpu.wired_limit_mb is" in proc.stdout and "sudo sysctl iogpu.wired_limit_mb=123" in proc.stdout


def test_stop_signal_stops_the_training_run():
    import signal
    import time

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        script = tmp / "slow_train.py"
        script.write_text("import os, sys, time\nopen(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
        env = dict(os.environ, PYTHON_BIN=sys.executable, TRAIN_SCRIPT=str(script), RETRY_SLEEP="0",
                   RESTART_LOG=str(tmp / "restarts.log"))
        proc = subprocess.Popen(["bash", str(WRAPPER), str(tmp / "pid")], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        for _ in range(100):
            if (tmp / "pid").exists() and (tmp / "pid").read_text():
                break
            time.sleep(0.1)
        child = int((tmp / "pid").read_text())
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 130
        time.sleep(0.5)
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            pass
        else:
            os.kill(child, signal.SIGKILL)
            raise AssertionError("the training process was left running")
        assert "stop signal received" in (tmp / "restarts.log").read_text()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
