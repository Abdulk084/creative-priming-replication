#!/bin/bash
# Supervisor for the Qwen3-8B answer server of the 8B test (EXPERIMENT_LOG section 29g; driver runs/eval8b/run_8b.sh).
# Same logic as scripts/run_response_server.sh (left untouched: the 1.7B chain depends on it), plus three changes
# from the 2026-12-24 review:
#   * OWNER_PID: if set, the supervisor stops the server and exits as soon as that process is gone, so a killed
#     driver never leaves 16+ GB of 8B weights resident and restarting forever.
#   * Sleeps and health checks run as background jobs followed by `wait`, so TERM is handled within a second
#     (bash runs a trap only after the current foreground command ends).
#   * MODEL should be a local snapshot path (the driver passes the pinned, verified snapshot and HF_HUB_OFFLINE=1),
#     so a restart never looks up the Hub's moving "main".
#
# Why a supervisor: when mlx_lm.server runs out of GPU memory its generation thread dies but the process keeps
# listening (seen 2026-12-22), so every request fails while the port looks alive. This loop restarts the server when
# it exits OR when a tiny health request fails 3 times in a row; the client retries until it is back.
#
# Memory at decode concurrency 16 (review estimate from the measured 1.7B peaks): weights 16.4 GB + KV up to about
# 15 GB at peak (147,456 bytes per token, 16 slots padded to the longest, plus copies when the batch changes), so
# about 31.5 GB peak next to the idle 1.7B server (4-7 GB) under the 40 GB Metal limit: it fits, with a few GB spare.
# The driver logs this server's footprint and drops to concurrency 12 if the pilot peaks above 33 GB.
#
# Usage: [MODEL=path] [OWNER_PID=pid] [MLX_CACHE_LIMIT_GB=0.5] scripts/run_response_server_8b.sh [port] [concurrency]
#   defaults: port 8091, decode concurrency 16. Stop: kill this script's pid. Log: logs/response_server_8b.log
set -u
cd "$(dirname "$0")/.." || exit 1
PORT="${1:-8091}"
CONC="${2:-16}"
MODEL="${MODEL:-mlx-community/Qwen3-8B-bf16}"
LOG="${LOG:-logs/response_server_8b.log}"
OWNER_PID="${OWNER_PID:-}"
HC="logs/.health_8b.$$"
mkdir -p logs
SERVER_PID=""

stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
  rm -f "$HC"
}
trap 'stop_server; pkill -P $$ 2>/dev/null; exit 0' INT TERM HUP  # also its own nap/health children

nap() { sleep "$1" & wait $!; }

owner_gone() { [ -n "$OWNER_PID" ] && ! kill -0 "$OWNER_PID" 2>/dev/null; }

health() {
  rm -f "$HC"
  curl -s --max-time 120 -o "$HC" "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"default_model","messages":[{"role":"user","content":"Say ok."}],"max_tokens":2,"temperature":0}' &
  wait $!
  grep -q '"choices"' "$HC" 2>/dev/null
}

while true; do
  owner_gone && { echo "$(date '+%F %T') owner $OWNER_PID gone; exiting" >> "$LOG"; stop_server; exit 0; }
  echo "$(date '+%F %T') starting $MODEL on port $PORT, decode concurrency $CONC" >> "$LOG"
  .venv/bin/python scripts/mlx_server_capped.py --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --decode-concurrency "$CONC" --prompt-concurrency 8 \
    --prompt-cache-size 1 >> "$LOG" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 90); do health && break; kill -0 "$SERVER_PID" 2>/dev/null || break; nap 2; done
  fails=0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    nap 60
    if owner_gone; then
      echo "$(date '+%F %T') owner $OWNER_PID gone; stopping the server" >> "$LOG"
      stop_server; exit 0
    fi
    if health; then fails=0; else fails=$((fails + 1)); fi
    if [ "$fails" -ge 3 ]; then
      echo "$(date '+%F %T') health check failed 3 times in a row; restarting" >> "$LOG"
      break
    fi
  done
  stop_server
  echo "$(date '+%F %T') server stopped; restarting in 10 s" >> "$LOG"
  nap 10
done
