"""Start and stop local mlx_lm.server processes (OpenAI-compatible) for the response model and the judges.

    with MLXServer("mlx-community/Qwen3-1.7B-bf16", port=8090, log="logs/resp.log") as url:
        client = ChatClient(url)

mlx_lm.server batches concurrent requests itself (see cp/clients.py notes); one server per model.

Memory: on this Mac the servers share the 48 GB of unified memory with the training process (reward
model, embedder, policy). Each in-flight request holds a KV cache (Qwen3-1.7B: ~114 KB per token, so 32
requests x 1,500 tokens = 5.5 GB; Llama-3.1-8B: ~131 KB per token), and by default the server also keeps
up to 10 finished prompt caches with no byte limit. A Metal out-of-memory error kills the server's
generation thread (requests then fail with HTTP 404). Defaults here: 16 concurrent decodes and a 4 GB
prompt-cache cap; keep the client's concurrency at or below decode_concurrency.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import openai

ROOT = Path(__file__).resolve().parents[1]


class MLXServer:
    def __init__(self, model, port, log=None, decode_concurrency=16, prompt_concurrency=8, host="127.0.0.1",
                 prompt_cache_bytes="4GB", extra_args=(), ready_timeout=900.0):
        self.model = model
        self.port = port
        self.host = host
        self.log = Path(log) if log else ROOT / "logs" / f"mlx_server_{port}.log"
        self.args = [
            sys.executable, "-m", "mlx_lm", "server", "--model", model, "--host", host, "--port", str(port),
            "--decode-concurrency", str(decode_concurrency), "--prompt-concurrency", str(prompt_concurrency),
            *(["--prompt-cache-bytes", str(prompt_cache_bytes)] if prompt_cache_bytes else []),
            *extra_args,
        ]
        self.ready_timeout = ready_timeout
        self.proc = None

    @property
    def url(self):
        return f"http://{self.host}:{self.port}/v1"

    def start(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log, "a")
        self._log_file.write(f"\n=== {time.ctime()} {' '.join(self.args)}\n")
        self._log_file.flush()
        # A new process group, so stop() also ends any child the server spawns.
        self.proc = subprocess.Popen(self.args, stdout=self._log_file, stderr=subprocess.STDOUT,
                                     start_new_session=True, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
        client = openai.OpenAI(base_url=self.url, api_key="EMPTY", max_retries=0, timeout=10)
        deadline = time.time() + self.ready_timeout
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"mlx_lm.server for {self.model} exited with code {self.proc.returncode}; "
                                   f"see {self.log}")
            try:
                client.models.list()
                break
            except openai.APIConnectionError:
                if time.time() > deadline:
                    self.stop()
                    raise TimeoutError(f"mlx_lm.server for {self.model} not ready after {self.ready_timeout} s")
                time.sleep(1.0)
        # The model loads lazily on the first request; warm it up so timings exclude loading.
        client.chat.completions.create(model="default_model", messages=[{"role": "user", "content": "hi"}],
                                       max_tokens=4)
        return self.url

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=30)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.proc = None
        if getattr(self, "_log_file", None):
            self._log_file.close()
            self._log_file = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False
