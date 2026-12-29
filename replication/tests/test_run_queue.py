"""Tests for scripts/run_queue.sh (the GPU job queue) and scripts/run_model_server.sh, with fake jobs and fake servers.

Run: .venv/bin/python tests/test_run_queue.py
No model, no GPU, no real server: jobs are one-line shell commands; the "mlx servers" are tiny Python HTTP servers on
random free ports (never 8090, 8093 or 8094). Every process pattern the runner uses is overridden with a random
token, and each server test first checks that the token matches no running process, so nothing outside the test
(the live training run, its response server) can be found, let alone stopped. Processes started by a test are
stopped at its end (only those whose command line holds the test's token).
"""

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNNER = ROOT / "scripts" / "run_queue.sh"
MODEL_SERVER = ROOT / "scripts" / "run_model_server.sh"
REAL_PORTS = {8090, 8093, 8094}


def base_env(tmp, token, **extra):
    tmp = Path(tmp)
    env = dict(os.environ)
    env.update({
        "QUEUE_FILE": str(tmp / "jobs.txt"), "QUEUE_STATE_DIR": str(tmp / "state"), "QUEUE_LOG": str(tmp / "queue.log"),
        "QUEUE_JOB_LOG_DIR": str(tmp / "joblogs"), "QUEUE_WAIT_DONE_FILE": "", "QUEUE_BUSY_PATTERN": f"busy_{token}",
        "QUEUE_POLL": "1", "QUEUE_WAIT_LOG_EVERY": "0", "QUEUE_RETRY_SLEEP": "0", "QUEUE_CAFFEINATE": "",
        "QUEUE_STOP_GRACE": "10", "QUEUE_SERVER_OUT_DIR": str(tmp / "serverlogs"), "QUEUE_SERVER_WAIT": "60",
        "QUEUE_HEALTH_POLL": "1",
        # never the real servers: patterns that only this test's processes can match
        "QUEUE_RESPONSE_SUPERVISOR_PATTERN": f"fake_response_supervisor_{token}\\.sh",
        "QUEUE_MODEL_SUPERVISOR_PATTERN": f"^(/bin/)?bash [^ ]*run_model_server_{token}\\.sh ",
        "QUEUE_SERVER_CMD_PATTERN": f"fake_mlx_server_{token}\\.py",
        "QUEUE_MODEL_PROC_PATTERN": f"fake_mlx_server_{token}\\.py --model [^ ]*merged_{token}/",
        "QUEUE_RESPONSE_PORT": "1", "QUEUE_RESPONSE_SERVER_SCRIPT": str(tmp / "none.sh"),
        "QUEUE_MODEL_SERVER_SCRIPT": str(tmp / "none.sh"),
        "PYTHON_BIN": sys.executable,
    })
    env.update({k: str(v) for k, v in extra.items()})
    return env


def write_jobs(tmp, lines):
    Path(tmp, "jobs.txt").write_text("\n".join(lines) + "\n")


def run(tmp, token, *args, timeout=120, **extra):
    return subprocess.run(["/bin/bash", str(RUNNER), *map(str, args)], env=base_env(tmp, token, **extra),
                          capture_output=True,
                          text=True, timeout=timeout)


def state(tmp, name, kind):
    f = Path(tmp, "state", f"{name}.{kind}")
    if not f.exists():
        return None
    return dict(line.split("=", 1) for line in f.read_text().splitlines() if "=" in line)


def new_token():
    return "t" + uuid.uuid4().hex[:12]


def pids_matching(text):
    out = subprocess.run(["pgrep", "-f", text], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def cleanup(token):
    """Stop the processes this test started (their command line holds the token), supervisors first."""
    for _ in range(3):
        pids = pids_matching(token)
        if not pids:
            return
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.5)


def wait_for(cond, timeout=30.0, step=0.2):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


# ---------------------------------------------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------------------------------------------

def test_runs_jobs_in_order_and_records_state():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp, "order")
        write_jobs(tmp, ["# a comment", "", f"one   echo one >> {out}", f"two echo two >> {out}  # GPU ~1 h",
                         f"three echo three >> {out}"])
        proc = run(tmp, tok, "run")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert out.read_text().split() == ["one", "two", "three"]
        for name in ("one", "two", "three"):
            st = state(tmp, name, "done")
            assert st and st["exit_code"] == "0" and st["attempts"] == "1" and st["state"] == "done", st
            assert st["started"] and st["ended"] and int(st["seconds"]) >= 0
            assert Path(tmp, "state", f"{name}.attempts").read_text().count("exit=0") == 1
            assert "queue job" in Path(tmp, "joblogs", f"{name}.log").read_text()
        log = Path(tmp, "queue.log").read_text()
        assert "queue finished: all 3 jobs are done" in log
        assert "finished" in Path(tmp, "state", "runner_status").read_text()
        st = run(tmp, tok, "status")
        assert st.returncode == 0 and "two" in st.stdout and "GPU ~1 h" in st.stdout and "done (" in st.stdout


def test_done_jobs_are_skipped_on_restart():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp, "order")
        write_jobs(tmp, [f"one echo one >> {out}", f"two echo two >> {out}"])
        assert run(tmp, tok, "run").returncode == 0
        proc = run(tmp, tok, "run")
        assert proc.returncode == 0
        assert out.read_text().split() == ["one", "two"]  # nothing ran twice
        assert proc.stdout.count("done before, skipped") == 2


def test_transient_failure_is_retried_then_succeeds():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        cnt = Path(tmp, "count")
        # fails twice with exit 3, then succeeds
        job = (f"n=$(cat {cnt} 2>/dev/null || echo 0); n=$((n+1)); echo $n > {cnt}; "
               f"[ $n -ge 3 ] || exit 3; echo ok >> {tmp}/done_marker")
        write_jobs(tmp, [f"flaky {job}", f"after echo after >> {tmp}/after"])
        proc = run(tmp, tok, "run")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert cnt.read_text().strip() == "3"
        st = state(tmp, "flaky", "done")
        assert st["attempts"] == "3"
        attempts = Path(tmp, "state", "flaky.attempts").read_text().splitlines()
        assert [a.split("exit=")[1] for a in attempts] == ["3", "3", "0"]
        assert proc.stdout.count("retry ") == 2
        assert Path(tmp, "after").exists()


def test_retries_run_out_and_the_queue_stops():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        cnt = Path(tmp, "count")
        write_jobs(tmp, [f"first echo first >> {tmp}/order",
                         f"broken n=$(cat {cnt} 2>/dev/null || echo 0); echo $((n+1)) > {cnt}; exit 5",
                         f"later echo later >> {tmp}/order"])
        proc = run(tmp, tok, "run", QUEUE_MAX_RETRIES=3)
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert cnt.read_text().strip() == "4"  # the first try and 3 retries
        st = state(tmp, "broken", "failed")
        assert st["exit_code"] == "5" and st["attempts"] == "4"
        assert state(tmp, "broken", "done") is None
        assert Path(tmp, "order").read_text().split() == ["first"]  # later never ran
        assert "QUEUE STOPPED: job broken failed 4 times" in proc.stdout
        assert "STOPPED" in Path(tmp, "state", "runner_status").read_text()


def test_exit_78_stops_the_queue_without_a_retry():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        cnt = Path(tmp, "count")
        write_jobs(tmp, [f"setup n=$(cat {cnt} 2>/dev/null || echo 0); echo $((n+1)) > {cnt}; "
                         f"echo 'FATAL: the key was rejected' >&2; exit 78",
                         f"later echo later >> {tmp}/later"])
        proc = run(tmp, tok, "run")
        assert proc.returncode == 78, proc.stdout + proc.stderr
        assert cnt.read_text().strip() == "1"  # never retried
        st = state(tmp, "setup", "failed")
        assert st["exit_code"] == "78" and st["attempts"] == "1" and "not retried" in st["note"]
        assert not Path(tmp, "later").exists()
        assert "QUEUE STOPPED: job setup exited with code 78" in proc.stdout
        assert "FATAL: the key was rejected" in Path(tmp, "joblogs", "setup.log").read_text()


def test_restart_reruns_the_first_unfinished_job_and_continues():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        fixed, order = Path(tmp, "fixed"), Path(tmp, "order")
        write_jobs(tmp, [f"one echo one >> {order}",
                         f"two {RUNNER} require {fixed} && echo two >> {order}",
                         f"three echo three >> {order}"])
        proc = run(tmp, tok, "run")
        assert proc.returncode == 78  # `require` of a missing path is a fatal setup error
        assert f"note: job two needs {fixed}, which does not exist yet" in proc.stdout  # warned up front
        assert order.read_text().split() == ["one"]
        fixed.write_text("now it exists")
        proc = run(tmp, tok, "run")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert order.read_text().split() == ["one", "two", "three"]
        assert "job one: done before, skipped" in proc.stdout
        assert "job two: failed before (exit_code=78); running it again" in proc.stdout
        assert state(tmp, "two", "done")["exit_code"] == "0"
        assert state(tmp, "two", "failed")["exit_code"] == "78"  # history is kept, never deleted


def test_waits_for_the_live_run_to_finish():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        done = Path(tmp, "TRAINING_DONE")
        write_jobs(tmp, [f"job echo ran >> {tmp}/ran"])
        p = subprocess.Popen(["/bin/bash", str(RUNNER), "run"], env=base_env(tmp, tok, QUEUE_WAIT_DONE_FILE=done),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            time.sleep(3)
            assert p.poll() is None and not Path(tmp, "ran").exists()
            assert "waiting for the live run" in Path(tmp, "state", "runner_status").read_text()
            assert "no training process is running" in Path(tmp, "queue.log").read_text()  # the warning
            done.write_text("{}")
            assert p.wait(timeout=30) == 0
            assert Path(tmp, "ran").exists()
        finally:
            if p.poll() is None:
                p.kill()


def test_waits_while_a_gpu_process_runs():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        busy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)", f"busy_{tok}"])
        try:
            write_jobs(tmp, [f"job date +%s > {tmp}/start"])
            t0 = time.time()
            proc = run(tmp, tok, "run")
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert busy.poll() is not None  # the job started only after the busy process ended
            assert time.time() - t0 >= 3
            assert "a GPU process is still running" in proc.stdout
        finally:
            if busy.poll() is None:
                busy.kill()


def test_stop_signal_stops_the_job_and_a_restart_runs_it_again():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        pidf, flag = Path(tmp, "pid"), Path(tmp, "second")
        job = (f"if [ -f {flag} ]; then echo second >> {tmp}/ran; exit 0; fi; "
               f"sleep 300 & echo $! > {pidf}; wait")
        write_jobs(tmp, [f"long {job}", f"next echo next >> {tmp}/ran"])
        p = subprocess.Popen(["/bin/bash", str(RUNNER), "run"], env=base_env(tmp, tok), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        try:
            assert wait_for(lambda: pidf.exists() and pidf.read_text().strip())
            child = int(pidf.read_text())
            p.send_signal(signal.SIGTERM)
            assert p.wait(timeout=30) == 130
            assert wait_for(lambda: not _alive(child), timeout=10), "the job's process was left running"
            assert state(tmp, "long", "done") is None and state(tmp, "long", "failed") is None
            assert "exit=interrupted" in Path(tmp, "state", "long.attempts").read_text()
            assert "stopped by a signal during long" in Path(tmp, "state", "runner_status").read_text()
            flag.write_text("")
            proc = run(tmp, tok, "run")
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert Path(tmp, "ran").read_text().split() == ["second", "next"]
        finally:
            if p.poll() is None:
                p.kill()
            cleanup(tok)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie is gone for our purposes
    st = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def test_a_second_runner_is_refused():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        write_jobs(tmp, ["long sleep 30"])
        p = subprocess.Popen(["/bin/bash", str(RUNNER), "run"], env=base_env(tmp, tok), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        try:
            assert wait_for(lambda: "running long" in _read(Path(tmp, "state", "runner_status")))
            proc = run(tmp, tok, "run")
            assert proc.returncode == 1 and "already running" in proc.stderr
            assert f"running (pid {p.pid})" in run(tmp, tok, "status").stdout
        finally:
            p.send_signal(signal.SIGTERM)
            p.wait(timeout=30)


def _read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def test_queue_file_comments_continuations_and_errors():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp, "out")
        write_jobs(tmp, ["# header", "   # indented comment", f"a echo a >> {out}",
                         f"b echo b \\", f"    c \\", f"    d >> {out}  # GPU ~2 h"])
        st = run(tmp, tok, "status")
        assert st.returncode == 0, st.stderr
        assert [line.split()[0] for line in st.stdout.splitlines()[1:]] == ["a", "b"]
        assert "GPU ~2 h" in st.stdout
        show = run(tmp, tok, "show", "b").stdout
        assert show.startswith("b\techo b ") and "# GPU ~2 h" in show
        assert run(tmp, tok, "run").returncode == 0
        assert out.read_text().splitlines() == ["a", "b c d"]
        write_jobs(tmp, ["x echo 1", "x echo 2"])
        st = run(tmp, tok, "status")
        assert st.returncode == 2 and "appears twice" in st.stderr
        write_jobs(tmp, ["bad/name echo 1"])
        assert run(tmp, tok, "run").returncode == 2
        write_jobs(tmp, ["lonely"])
        st = run(tmp, tok, "status")
        assert st.returncode == 2 and "has no command" in st.stderr


def test_require():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        assert run(tmp, tok, "require", tmp, str(RUNNER)).returncode == 0
        proc = run(tmp, tok, "require", tmp, f"{tmp}/missing")
        assert proc.returncode == 78 and "missing" in proc.stdout


# ---------------------------------------------------------------------------------------------------------------
# The real queue file
# ---------------------------------------------------------------------------------------------------------------

EXPECTED_JOBS = ["eval_direct", "eval_cp_untrained", "eval_cp_dev_s200", "train_cp_nodev", "eval_cp_nodev_s200",
                 "train_dgrpo", "eval_dgrpo_s200", "train_darling", "eval_darling_s200", "eval_darling_s1000",
                 "eval_cp_dev_s100", "eval_cp_dev_s175", "summarize"]


def real_jobs():
    tok = new_token()
    with tempfile.TemporaryDirectory() as tmp:
        proc = run(tmp, tok, "show", QUEUE_FILE=ROOT / "queue" / "jobs.txt")
        assert proc.returncode == 0, proc.stderr
        return [tuple(line.split("\t", 1)) for line in proc.stdout.splitlines()]


def test_real_queue_file_parses_in_the_planned_order():
    jobs = real_jobs()
    assert [n for n, _ in jobs] == EXPECTED_JOBS
    for name, cmd in jobs:
        assert "# GPU" in cmd, f"{name} has no GPU-hours note"
        bad = [w for w in ("rm ", "rm -", "rmdir", "mv ", "--force") if w in cmd]
        assert not bad, f"{name} may delete or move files: {bad}"


def test_real_queue_eval_commands_use_the_paper_settings():
    import scripts.eval_noveltybench as ev
    import scripts.queue_tools as qt

    for name, cmd in real_jobs():
        if not name.startswith("eval_"):
            continue
        seg = cmd.split("scripts/eval_noveltybench.py", 1)[1].split("&&", 1)[0]
        argv = shlex.split(seg)
        args = ev.parse_args(argv)
        run_dir = f"runs/eval/{name[len('eval_'):]}"
        assert args.run_dir == run_dir, (name, args.run_dir)
        assert args.config == "configs/eval_paper_judge.yaml"
        assert (args.n, args.temperature, args.top_p, args.max_tokens, args.thinking) == (64, 1.0, 1.0, 4096, "on")
        assert f"check-eval {run_dir}" in cmd and "summarize_results.py" in cmd
        if name != "eval_direct":
            assert args.reference_run == "runs/eval/direct" and "require" in cmd
        if "cp" in name:
            assert args.method == "primer"
            assert Path(args.primer_template).name == "template_01.txt"
            assert (args.primer_temperature, args.primer_top_p, args.primer_max_tokens, args.primer_thinking) == (
                1.0, 1.0, 512, "off")
            assert args.response_url == "http://127.0.0.1:8090/v1"
            want_primer = "http://127.0.0.1:8090/v1" if name == "eval_cp_untrained" else "http://127.0.0.1:8093/v1"
            assert args.primer_url == want_primer
        else:
            assert args.method == "direct"
            want = "http://127.0.0.1:8090/v1" if name == "eval_direct" else "http://127.0.0.1:8094/v1"
            assert args.response_url == want
        # a trained model: merged from an export that its config really writes, served on the port the eval uses
        if "queue_tools.py merge" in cmd:
            m = shlex.split(cmd.split("queue_tools.py merge", 1)[1].split("&&", 1)[0])
            cfg, step, out = m[m.index("--config") + 1], int(m[m.index("--step") + 1]), m[-1]
            assert out == f"runs/merged/{name[len('eval_'):]}"
            if Path(ROOT, cfg).exists():
                exports = qt.load_config(cfg).get("export_weights_steps")
                assert step in exports, (name, cfg, step, exports)
            port = "8093" if args.method == "primer" else "8094"
            assert f"start-model-server {out} {port}" in cmd and f"stop-model-server {port}" in cmd
            assert "--dtype" not in cmd.split("queue_tools.py merge", 1)[1].split("&&", 1)[0]  # float32 default


def test_real_queue_training_commands():
    for name, cmd in real_jobs():
        if not name.startswith("train_"):
            continue
        cfg = {"train_cp_nodev": "configs/cp_small_lora_nodev.yaml", "train_dgrpo": "configs/dgrpo_small_lora.yaml",
               "train_darling": "configs/darling_small_lora.yaml"}[name]
        assert f"check-train-config {cfg}" in cmd and f"training-servers {cfg}" in cmd
        assert f"scripts/run_train_resumable.sh --config {cfg}" in cmd
        assert cmd.index("check-train-config") < cmd.index("training-servers") < cmd.index("run_train_resumable")
        if name != "train_cp_nodev":
            assert "queue_tools.py trainer" in cmd and 'TRAIN_SCRIPT="$TRAIN_SCRIPT"' in cmd
        else:
            # Review fix: the CP ablation trains on the live run's frozen prompt list (train_cp.py has no
            # data_composition_from), copied before the trainer's first start and checked on every later start.
            seed = f"queue_tools.py seed-composition --from runs/cp_small_lora_fallback --config {cfg}"
            assert seed in cmd and cmd.index(seed) < cmd.index("run_train_resumable"), cmd
            assert "require" in cmd and "runs/cp_small_lora_fallback/data_composition.json" in cmd


def test_real_queue_clients_never_send_a_server_more_than_it_decodes():
    """Review fix (problem 3). Every eval job starts the servers it talks to; the requests it keeps in flight to each
    one (response: --response_concurrency or --concurrency; primer: --concurrency) are at most that server's decode
    concurrency. Otherwise requests wait in the server's queue and the supervisor's health ping waits behind them
    (curl --max-time 120, restart after 3 misses), which can restart a healthy server in the middle of an eval."""
    import re
    from urllib.parse import urlparse

    import scripts.eval_noveltybench as ev

    queue_sh = RUNNER.read_text()
    base_conc = int(re.search(r'RESPONSE_CONC="\$\{QUEUE_RESPONSE_CONC:-(\d+)\}"', queue_sh).group(1))
    base_port = int(re.search(r'RESPONSE_PORT="\$\{QUEUE_RESPONSE_PORT:-(\d+)\}"', queue_sh).group(1))
    model_default = int(re.search(r'CONC="\$\{3:-(\d+)\}"', MODEL_SERVER.read_text()).group(1))
    checked = 0
    for name, cmd in real_jobs():
        if "scripts/eval_noveltybench.py" not in cmd:
            continue
        servers = {}
        if re.search(r"run_queue\.sh start-server(\s|$)", cmd):
            servers[base_port] = base_conc
        for m in re.finditer(r"run_queue\.sh start-model-server (\S+) (\d+)(?: (\d+))?", cmd):
            servers[int(m.group(2))] = int(m.group(3)) if m.group(3) else model_default
        seg = cmd.split("scripts/eval_noveltybench.py", 1)[1].split("&&", 1)[0]
        args = ev.parse_args(shlex.split(seg))
        resp_port = urlparse(args.response_url).port
        assert resp_port in servers, (name, resp_port, servers)
        assert ev.response_concurrency(args) <= servers[resp_port], (name, ev.response_concurrency(args), servers)
        if args.method == "primer" and args.primer_backend == "openai":
            primer_port = urlparse(args.primer_url).port
            assert primer_port in servers, (name, primer_port, servers)
            assert args.concurrency <= servers[primer_port], (name, args.concurrency, servers)
        if resp_port == 8094:
            # the float32 response models: 16 in flight on both sides, the judge (--concurrency) still at 32
            assert servers[8094] == 16 and ev.response_concurrency(args) == 16 and args.concurrency == 32, name
        checked += 1
    assert checked == len([n for n in EXPECTED_JOBS if n.startswith("eval_")])


# ---------------------------------------------------------------------------------------------------------------
# Server helpers (fake servers on random ports)
# ---------------------------------------------------------------------------------------------------------------

FAKE_SERVER = r'''
import argparse, json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="base")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, required=True)
args, _ = ap.parse_known_args()
class H(BaseHTTPRequestHandler):
    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self._send({"data": [{"id": args.model}]})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); self.rfile.read(n)
        self._send({"model": args.model, "choices": [{"message": {"content": "ok"}}]})
    def log_message(self, *a):
        pass
ThreadingHTTPServer((args.host, args.port), H).serve_forever()
'''

FAKE_RESPONSE_SUPERVISOR = r'''#!/bin/bash
# stands in for scripts/run_response_server.sh: same trap and loop shape, fake server
PORT="${1:-8090}"
SERVER_PID=""
stop_server() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; SERVER_PID=""; }
trap 'stop_server; exit 0' INT TERM
while true; do
  "$PYTHON_BIN" "$FAKE_SERVER_PY" --model base --host 127.0.0.1 --port "$PORT" &
  SERVER_PID=$!
  while kill -0 "$SERVER_PID" 2>/dev/null; do sleep 2; done
  sleep 1
done
'''


def free_port():
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in REAL_PORTS:
            return port


def server_env(tmp, tok, response_port):
    tmp = Path(tmp)
    (tmp / "scripts").mkdir(exist_ok=True)
    fake_py = tmp / f"fake_mlx_server_{tok}.py"
    fake_py.write_text(FAKE_SERVER)
    sup = tmp / f"fake_response_supervisor_{tok}.sh"
    sup.write_text(FAKE_RESPONSE_SUPERVISOR)
    ms = tmp / "scripts" / f"run_model_server_{tok}.sh"
    ms.write_bytes(MODEL_SERVER.read_bytes())  # the real model supervisor, under a test-only name
    return dict(QUEUE_RESPONSE_PORT=response_port, QUEUE_RESPONSE_SERVER_SCRIPT=sup, QUEUE_MODEL_SERVER_SCRIPT=ms,
                FAKE_SERVER_PY=fake_py, SERVER_PY=fake_py, HEALTH_EVERY=1,
                MODEL_SERVER_LOG=tmp / "model_server.log")


def health(port):
    try:
        out = subprocess.run(["curl", "-s", "--max-time", "5", f"http://127.0.0.1:{port}/v1/chat/completions",
                              "-d", "{}"], capture_output=True, text=True).stdout
        return json.loads(out).get("model")
    except (ValueError, OSError):
        return None


def listening(port):
    return bool(subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True,
                               text=True).stdout.strip())


def assert_token_unused(tok):
    assert not pids_matching(tok), "a process already matches the test token"


def test_response_server_start_reuse_stop():
    tok = new_token()
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        env = server_env(tmp, tok, port)
        assert_token_unused(tok)
        try:
            proc = run(tmp, tok, "start-server", **env)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert health(port) == "base"
            sup = pids_matching(f"fake_response_supervisor_{tok}")
            assert len(sup) == 1
            proc = run(tmp, tok, "start-server", **env)
            assert proc.returncode == 0 and "reusing it" in proc.stdout
            assert pids_matching(f"fake_response_supervisor_{tok}") == sup  # no second supervisor
            proc = run(tmp, tok, "stop-server", **env)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert wait_for(lambda: not pids_matching(tok), timeout=20), "supervisor or server left running"
            assert not listening(port)
        finally:
            cleanup(tok)


def test_start_server_replaces_an_unsupervised_server_and_refuses_a_foreign_one():
    tok = new_token()
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        env = server_env(tmp, tok, port)
        assert_token_unused(tok)
        foreign = None
        try:
            orphan = subprocess.Popen([sys.executable, str(env["FAKE_SERVER_PY"]), "--model", "orphan", "--port",
                                       str(port)])
            assert wait_for(lambda: health(port) == "orphan")
            proc = run(tmp, tok, "start-server", **env)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert "without a supervisor" in proc.stdout
            assert orphan.wait(timeout=10) is not None
            assert health(port) == "base"
            assert run(tmp, tok, "stop-server", **env).returncode == 0
            assert wait_for(lambda: not listening(port), timeout=20)
            # a program that is not one of our servers holds the port: fatal, and it is left alone
            foreign = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
                                        "--directory", tmp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            assert wait_for(lambda: listening(port))
            proc = run(tmp, tok, "start-server", **env)
            assert proc.returncode == 78 and "held by another program" in proc.stdout
            assert foreign.poll() is None
        finally:
            if foreign is not None and foreign.poll() is None:
                foreign.kill()
            cleanup(tok)


def test_model_server_start_reuse_switch_stop_and_orphans():
    tok = new_token()
    port, rport = free_port(), free_port()
    with tempfile.TemporaryDirectory() as tmp:
        env = server_env(tmp, tok, rport)
        a, b = Path(tmp, f"merged_{tok}", "a"), Path(tmp, f"merged_{tok}", "b")
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        assert_token_unused(tok)
        try:
            proc = run(tmp, tok, "start-model-server", a, port, 4, **env)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert health(port) == str(a)
            assert "decode concurrency 4" in Path(env["MODEL_SERVER_LOG"]).read_text()
            proc = run(tmp, tok, "start-model-server", a, port, 4, **env)
            assert proc.returncode == 0 and "reusing it" in proc.stdout
            proc = run(tmp, tok, "start-model-server", b, port, **env)
            assert proc.returncode == 0 and "serves another model" in proc.stdout
            assert health(port) == str(b)
            assert len(pids_matching(f"run_model_server_{tok}")) == 1
            # the base response server's port and a missing model folder are refused
            assert run(tmp, tok, "start-model-server", a, rport, **env).returncode == 78
            assert run(tmp, tok, "start-model-server", Path(tmp, "nope"), port, **env).returncode == 78
            proc = run(tmp, tok, "stop-model-server", port, **env)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert wait_for(lambda: not pids_matching(tok), timeout=20)
            assert not listening(port)
            # a merged-model server whose supervisor is gone is stopped by `stop-model-server` (no port)
            orphan = subprocess.Popen([sys.executable, str(env["FAKE_SERVER_PY"]), "--model", str(a), "--port",
                                       str(port)])
            assert wait_for(lambda: health(port) == str(a))
            proc = run(tmp, tok, "stop-model-server", **env)
            assert proc.returncode == 0 and "without a supervisor" in proc.stdout
            assert orphan.wait(timeout=30) is not None
        finally:
            cleanup(tok)


def test_training_servers_follow_the_config():
    tok = new_token()
    rport, mport = free_port(), free_port()
    with tempfile.TemporaryDirectory() as tmp:
        env = server_env(tmp, tok, rport)
        dev = Path(tmp, "dgrpo_dev.yaml")
        dev.write_text("method: dgrpo\nuse_deviation: true\n")
        nodev = Path(tmp, "darling_x.yaml")
        nodev.write_text("method: darling\nuse_deviation: false\n")
        m = Path(tmp, f"merged_{tok}", "m")
        m.mkdir(parents=True)
        assert_token_unused(tok)
        try:
            assert run(tmp, tok, "start-model-server", m, mport, **env).returncode == 0
            proc = run(tmp, tok, "training-servers", dev, **env)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert health(rport) == "base" and not listening(mport)  # model server stopped, response server up
            proc = run(tmp, tok, "training-servers", nodev, **env)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert wait_for(lambda: not listening(rport), timeout=20)  # not needed: stopped
            assert run(tmp, tok, "training-servers", Path(tmp, "missing.yaml"), **env).returncode == 78
        finally:
            cleanup(tok)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
