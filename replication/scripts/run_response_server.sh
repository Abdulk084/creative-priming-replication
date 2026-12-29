#!/bin/bash
# Supervise the local response-model server (frozen Qwen3-1.7B, mlx_lm.server) for training.
#
# Why: when mlx_lm.server runs out of GPU memory its generation thread dies but the process keeps
# listening, so every request fails while the port still looks alive (seen 2026-12-22 at
# --decode-concurrency 64). Training retries the response server forever (R3), so it would wait forever.
# This loop restarts the server when it exits OR when a tiny health request fails 3 times in a row.
# Training needs no change: its retries reach the fresh server once it is back.
# Pattern: supervisor + idempotent client retries (the client waits, the supervisor heals).
#
# Usage: scripts/run_response_server.sh [port] [decode_concurrency]
#   defaults: port 8090, decode concurrency 32 (64 ran out of memory on its own; 32 measured 528 tok/s).
# Prompt cache limited to 1 entry: with 32 entries (even with a 2 GiB byte cap) it grew to 40 GB and ran out of
# Metal memory; with 1 entry the training-like load peaks at 10 GB at the same speed (measured 2026-12-22 with
# footprint, scripts/bench_response_memory.py).
# Stop: kill this script's pid (it stops the server too). Log: logs/response_server.log
set -u
cd "$(dirname "$0")/.." || exit 1
PORT="${1:-8090}"
CONC="${2:-32}"
MODEL="mlx-community/Qwen3-1.7B-bf16"
LOG="logs/response_server.log"
mkdir -p logs
SERVER_PID=""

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
  .venv/bin/python scripts/mlx_server_capped.py --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --decode-concurrency "$CONC" --prompt-concurrency 8 \
    --prompt-cache-size 1 >> "$LOG" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 90); do health && break; kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
  fails=0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    sleep 60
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
