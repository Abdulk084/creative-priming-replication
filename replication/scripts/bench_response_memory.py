"""Replay a training-like response load on a test server and sample its memory footprint.
Usage: bench_response_memory.py <port> <server_pid> <client_concurrency> <n_requests>"""
import json, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
from cp.templates import response_prompt
port, pid, conc, n = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows = [json.loads(l) for l in open("calib/primers_100.jsonl")]
reqs = [response_prompt(r["prompt"], r["primer"]) for r in rows for _ in range(8)][:n]
peak, stop = [0.0], [False]
def sample():
    while not stop[0]:
        out = subprocess.run(["footprint", "-p", pid], capture_output=True, text=True).stdout
        for tok in out.split("Footprint:")[1:2]:
            v, unit = tok.split()[:2]; gb = float(v) / (1024 if unit == "MB" else 1 if unit == "GB" else 1024**2)
            peak[0] = max(peak[0], gb)
        time.sleep(3)
threading.Thread(target=sample, daemon=True).start()
def go(text):
    body = json.dumps({"model": "default_model", "messages": [{"role": "user", "content": text}], "temperature": 1.0,
                       "top_p": 0.9, "top_k": 0, "min_p": 0.0, "max_tokens": 1024,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))["usage"]["completion_tokens"]
t0 = time.time()
with ThreadPoolExecutor(conc) as ex: toks = sum(ex.map(go, reqs))
stop[0] = True
dt = time.time() - t0
print(f"client_conc={conc} n={n} wall={dt:.0f}s tok/s={toks/dt:.0f} mean_len={toks/n:.0f} peak_footprint={peak[0]:.1f}GB")
