#!/bin/bash
# Supervise an mlx_lm server for a MERGED (trained) model, for the eval jobs of the queue (scripts/run_queue.sh).
#
# Why a second script: scripts/run_response_server.sh hard-codes the base model (mlx-community/Qwen3-1.7B-bf16) and
# is used by the live training run, so it is never edited. This script runs the same supervisor loop with the model
# and port as arguments: it restarts the server when it exits OR when a tiny health request fails 3 times in a row
# (an mlx server that ran out of GPU memory keeps its port open with a dead generation thread). Clients retry, the
# supervisor heals (pattern: supervisor + idempotent client retries).
#
# Usage: scripts/run_model_server.sh MODEL_DIR PORT [DECODE_CONCURRENCY]
#   MODEL_DIR  a Hugging Face model folder, for example runs/merged/cp_dev_s200 (scripts/queue_tools.py merge)
#   PORT       for example 8093 (trained primer) or 8094 (trained response model)
#   DECODE_CONCURRENCY  default 32.
#   GAP: not in the paper. The merged models are float32 (see scripts/queue_tools.py merge), which doubles the weight
#   and KV-cache memory of a bf16 model. A float32 response model generating 4096-token thinking answers needs about
#   6.9 GB + 16 x 4200 tokens x 224 KiB = 22 GB at concurrency 16, but about 36 GB at 32 (over the 40 GB GPU limit
#   with no room left), so the queue uses 16 for response models and 32 for primer models (short primers).
# Same server flags as the response server: --prompt-concurrency 8 and a 1-entry prompt cache (a larger prompt cache
# grew to 40 GB on 2026-12-22); scripts/mlx_server_capped.py caps the idle MLX buffer cache (MLX_CACHE_LIMIT_GB, 2).
# Stop: kill this script's pid and then the server it started (scripts/run_queue.sh stop-model-server does both).
# Log: logs/model_server_<PORT>.log. Settings for tests: PYTHON_BIN, SERVER_PY, MODEL_SERVER_LOG, HEALTH_EVERY.
set -u
cd "$(dirname "$0")/.." || exit 1
MODEL="${1:?usage: scripts/run_model_server.sh MODEL_DIR PORT [DECODE_CONCURRENCY]}"
PORT="${2:?usage: scripts/run_model_server.sh MODEL_DIR PORT [DECODE_CONCURRENCY]}"
CONC="${3:-32}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
SERVER_PY="${SERVER_PY:-scripts/mlx_server_capped.py}"
LOG="${MODEL_SERVER_LOG:-logs/model_server_${PORT}.log}"
HEALTH_EVERY="${HEALTH_EVERY:-60}"
mkdir -p "$(dirname "$LOG")"
SERVER_PID=""

if [ ! -e "$MODEL" ]; then
  echo "$(date '+%F %T') model folder $MODEL does not exist; not starting" >> "$LOG"
  exit 78
fi

stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
}
trap 'stop_server; exit 0' INT TERM

health() {
  curl -s --max-time 120 "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"default_model","messages":[{"role":"user","content":"Say ok."}],"max_tokens":2,"temperature":0}' \
    | grep -q '"choices"'
}

while true; do
  echo "$(date '+%F %T') starting $MODEL on port $PORT, decode concurrency $CONC" >> "$LOG"
  "$PYTHON_BIN" "$SERVER_PY" --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --decode-concurrency "$CONC" --prompt-concurrency 8 \
    --prompt-cache-size 1 >> "$LOG" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 90); do health && break; kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
  fails=0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    sleep "$HEALTH_EVERY"
    if health; then fails=0; else fails=$((fails + 1)); fi
    if [ "$fails" -ge 3 ]; then
      echo "$(date '+%F %T') health check failed 3 times in a row; restarting" >> "$LOG"
      break
    fi
  done
  stop_server
  echo "$(date '+%F %T') server stopped; restarting in 10 s" >> "$LOG"
  sleep 10
done
