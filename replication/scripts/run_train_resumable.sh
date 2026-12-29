#!/bin/bash
# Run scripts/train_cp.py until it finishes, restarting it after any crash (owner rule R2).
#
# Usage (paths are relative to the project folder; the script changes into it first):
#   scripts/run_train_resumable.sh --config configs/cp_small_final.yaml
# Every argument is passed to train_cp.py unchanged. train_cp.py resumes from the newest complete checkpoint by
# itself (--resume auto is its default), so a restart continues with the next unseen prompts.
#
# What it does:
#   * runs train_cp.py under `caffeinate -i`, so the Mac does not sleep while training;
#   * before each start, prints `sysctl iogpu.wired_limit_mb` and warns loudly if it is not 40960 (the owner
#     raises it with sudo; it resets on reboot). It still runs either way;
#   * after a non-zero exit it waits RETRY_SLEEP seconds (60) and starts again, up to MAX_TRIES starts (50);
#   * GAP: G20k (review fix): the count of starts goes back to 1 whenever a start made progress (it wrote at
#     least one new complete checkpoint; train_cp.py writes the step to $CP_PROGRESS_FILE). So MAX_TRIES is
#     "starts in a row without progress": many short outages spread over a long run do not use it up, but a
#     run that fails the same way every time still stops. RESET_ON_PROGRESS=0 gives the plain total count;
#   * logs every start and exit to RESTART_LOG (logs/train_restarts.log) and to the terminal;
#   * exits 0 when training finishes; exits 1 if it gives up; Ctrl-C (or kill) stops it and the training run;
#   * exit code 78 (EX_CONFIG) from train_cp.py means a fatal setup error that a restart cannot fix (the grader
#     rejected the API key, an unknown model id, a malformed request, a missing key file). It is NOT restarted:
#     the wrapper logs it and exits 78 too. (Outages and "out of credit" never exit: train_cp.py waits them out.)
#
# Settings can be changed with environment variables: PYTHON_BIN, TRAIN_SCRIPT, RETRY_SLEEP, MAX_TRIES,
# RESTART_LOG, EXPECTED_WIRED_MB, RESET_ON_PROGRESS.

set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-$ROOT/scripts/train_cp.py}"
RETRY_SLEEP="${RETRY_SLEEP:-60}"
MAX_TRIES="${MAX_TRIES:-50}"
RESTART_LOG="${RESTART_LOG:-$ROOT/logs/train_restarts.log}"
EXPECTED_WIRED_MB="${EXPECTED_WIRED_MB:-40960}"
RESET_ON_PROGRESS="${RESET_ON_PROGRESS:-1}"
CP_PROGRESS_FILE="$(mktemp "${TMPDIR:-/tmp}/cp_train_progress.XXXXXX")"
export CP_PROGRESS_FILE
trap 'rm -f "$CP_PROGRESS_FILE"' EXIT

mkdir -p "$(dirname "$RESTART_LOG")"
# Relative paths in the configs (data/..., runs/...) are relative to the project folder.
cd "$ROOT" || exit 1

log() {
    local line
    line="[$(date '+%Y-%m-%d %H:%M:%S')] run_train_resumable: $*"
    echo "$line"
    echo "$line" >> "$RESTART_LOG"
}

child=""
stop() {
    log "stop signal received; stopping the training run (pid ${child:-none}) and exiting"
    if [ -n "$child" ]; then
        # caffeinate does not pass signals on: stop its child (train_cp.py) first, then caffeinate.
        pkill -TERM -P "$child" 2>/dev/null
        kill -TERM "$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    exit 130
}
trap stop INT TERM

check_wired_limit() {
    local out value
    out="$(sysctl iogpu.wired_limit_mb 2>&1)"
    echo "$out"
    value="$(echo "$out" | awk -F': *' '/iogpu.wired_limit_mb/ {print $2}')"
    if [ "$value" != "$EXPECTED_WIRED_MB" ]; then
        echo "################################################################################"
        echo "WARNING: iogpu.wired_limit_mb is '${value:-unknown}', not $EXPECTED_WIRED_MB."
        echo "The Metal wired-memory limit resets on every reboot. Full fine-tuning may run out"
        echo "of GPU memory. To raise it (needs your password):"
        echo "    sudo sysctl iogpu.wired_limit_mb=$EXPECTED_WIRED_MB"
        echo "Continuing anyway."
        echo "################################################################################"
        log "WARNING iogpu.wired_limit_mb=${value:-unknown} (expected $EXPECTED_WIRED_MB)"
    fi
}

progress() {
    cat "$CP_PROGRESS_FILE" 2>/dev/null
}

try=1
total=0
while [ "$try" -le "$MAX_TRIES" ]; do
    check_wired_limit
    total=$((total + 1))
    before="$(progress)"
    log "start $try/$MAX_TRIES (number $total overall): caffeinate -i $PYTHON_BIN $TRAIN_SCRIPT $*"
    caffeinate -i "$PYTHON_BIN" "$TRAIN_SCRIPT" "$@" &
    child=$!
    wait "$child"
    code=$?
    child=""
    if [ "$code" -eq 0 ]; then
        log "training finished (exit 0) after $total start(s)"
        exit 0
    fi
    if [ "$code" -eq 78 ]; then
        # Principle: classify errors transient vs fatal, retry only the transient. A restart would fail the same way.
        log "training stopped with exit code 78 (EX_CONFIG: a fatal setup error such as a rejected API key or an unknown model id); not restarting. Fix the cause shown above, then start again."
        exit 78
    fi
    after="$(progress)"
    if [ "$RESET_ON_PROGRESS" = "1" ] && [ -n "$after" ] && [ "$after" != "$before" ]; then
        log "this run made progress (checkpoint ${before:-none} -> $after); the try count goes back to 1"
        try=0
    elif [ "$try" -ge "$MAX_TRIES" ]; then
        break
    fi
    log "training exited with code $code; restarting with resume in $RETRY_SLEEP s"
    sleep "$RETRY_SLEEP" &
    child=$!
    wait "$child"
    child=""
    try=$((try + 1))
done
log "giving up after $MAX_TRIES starts in a row without progress ($total overall, last exit code $code)"
exit 1
