#!/bin/bash
# Pause-safe GPU job queue: runs the remaining replication work in queue/jobs.txt one job at a time, without a human.
#
# Start it (one command, detached, survives closing the terminal; logs go to logs/queue.log):
#     nohup scripts/run_queue.sh run >> logs/queue.out 2>&1 &
# See where it is:   scripts/run_queue.sh status        Stop it: kill <pid in queue/state/runner.pid>
#
# Subcommands:
#   run                       run the queue (the default)
#   status                    each job's state (done / failed / pending) and the runner's last status line
#   show [NAME]               the exact command of every job (or of one), as the runner will run it
#   start-server              make sure the base response server is up on port 8090 (scripts/run_response_server.sh,
#                             started detached with nohup, like the live run; an existing one is reused)
#   stop-server               stop it: first its supervisor, then the mlx_server_capped.py it started
#   start-model-server MODEL_DIR PORT [CONC]   the same for a merged model (scripts/run_model_server.sh)
#   stop-model-server [PORT]  stop the model server on PORT, or every model server (also one left without a supervisor)
#   training-servers CONFIG   before a training job: stop every model server, then start the response server if the
#                             run talks to it (CP always; DGRPO / DARLING only with use_deviation), else stop it
#   require PATH...           exit 78 (fatal setup) if a path is missing
#
# What `run` does (owner rules: pause-safe, never deletes anything):
#   * waits until the live CP run has finished: runs/cp_small_lora_fallback/TRAINING_DONE exists and no training,
#     eval or merge process is running (checked again before every job, so two GPU jobs never overlap);
#   * runs the jobs in file order; a job is a shell command (run with bash -c in the project folder, in its own
#     process group, output appended to logs/queue_jobs/<name>.log);
#   * records each job in queue/state/<name>.done or <name>.failed (exit code, attempts, start and end times) and every
#     attempt in queue/state/<name>.attempts. On its own restart it skips .done jobs and re-runs the first unfinished
#     one; every job is resumable by itself, so a re-run continues where it stopped;
#   * exit 78 (EX_CONFIG, fatal setup: a rejected key, a missing file, a wrong config) marks the job failed and STOPS
#     the queue with a loud message: later jobs never run on a broken setup. Any other non-zero exit is retried up to
#     3 times, 60 s apart; then the job is marked failed and the queue stops (exit 1). Principle: classify errors
#     transient vs fatal, retry only the transient;
#   * runs under caffeinate -i (the Mac does not sleep while the queue is alive);
#   * one runner at a time (queue/state/runner.pid); Ctrl-C or kill stops the running job (its whole process group;
#     servers started by jobs are detached and keep running) and the runner. Start it again to continue.
# GAP: not in the paper. Queue mechanics only; nothing here changes a result.
#
# Settings (environment variables, mainly for tests): QUEUE_FILE, QUEUE_STATE_DIR, QUEUE_LOG, QUEUE_JOB_LOG_DIR,
# QUEUE_WAIT_DONE_FILE ("" = do not wait), QUEUE_BUSY_PATTERN ("" = no process check), QUEUE_POLL, QUEUE_WAIT_LOG_EVERY,
# QUEUE_RETRY_SLEEP, QUEUE_MAX_RETRIES, QUEUE_STOP_GRACE, QUEUE_CAFFEINATE ("" = off), QUEUE_RESPONSE_SERVER_SCRIPT,
# QUEUE_RESPONSE_PORT, QUEUE_RESPONSE_CONC, QUEUE_RESPONSE_SUPERVISOR_PATTERN, QUEUE_MODEL_SERVER_SCRIPT,
# QUEUE_MODEL_SUPERVISOR_PATTERN, QUEUE_SERVER_CMD_PATTERN, QUEUE_MODEL_PROC_PATTERN, QUEUE_SERVER_WAIT,
# QUEUE_SERVER_OUT_DIR, QUEUE_HEALTH_POLL, QUEUE_TOOLS, PYTHON_BIN, EXPECTED_WIRED_MB.

set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT" || exit 1

EXIT_FATAL=78
QUEUE_FILE="${QUEUE_FILE:-$ROOT/queue/jobs.txt}"
STATE_DIR="${QUEUE_STATE_DIR:-$ROOT/queue/state}"
QUEUE_LOG="${QUEUE_LOG:-$ROOT/logs/queue.log}"
JOB_LOG_DIR="${QUEUE_JOB_LOG_DIR:-$ROOT/logs/queue_jobs}"
WAIT_DONE_FILE="${QUEUE_WAIT_DONE_FILE-$ROOT/runs/cp_small_lora_fallback/TRAINING_DONE}"
# Any of these running means the GPU is taken (the live run, a leftover job of an earlier runner, a manual run).
BUSY_PATTERN="${QUEUE_BUSY_PATTERN-scripts/(train_[A-Za-z0-9_]+|eval_noveltybench|merge_lora)\.py}"
POLL="${QUEUE_POLL:-300}"
WAIT_LOG_EVERY="${QUEUE_WAIT_LOG_EVERY:-1800}"
RETRY_SLEEP="${QUEUE_RETRY_SLEEP:-60}"
MAX_RETRIES="${QUEUE_MAX_RETRIES:-3}"
STOP_GRACE="${QUEUE_STOP_GRACE:-120}"
CAFFEINATE="${QUEUE_CAFFEINATE-caffeinate}"
EXPECTED_WIRED_MB="${EXPECTED_WIRED_MB:-40960}"

# Servers.
RESPONSE_SERVER_SCRIPT="${QUEUE_RESPONSE_SERVER_SCRIPT:-scripts/run_response_server.sh}"
RESPONSE_PORT="${QUEUE_RESPONSE_PORT:-8090}"
RESPONSE_CONC="${QUEUE_RESPONSE_CONC:-32}"
# The supervisor is "/bin/bash scripts/run_response_server.sh 8090 32" (the live run's, or one this script started).
# The pattern needs bash with the script as its first argument, so an editor or `less` on the file never matches.
RESPONSE_SUPERVISOR_PATTERN="${QUEUE_RESPONSE_SUPERVISOR_PATTERN:-^(/bin/)?bash [^ ]*scripts/run_response_server\.sh( |$)}"
MODEL_SERVER_SCRIPT="${QUEUE_MODEL_SERVER_SCRIPT:-scripts/run_model_server.sh}"
MODEL_SUPERVISOR_PATTERN="${QUEUE_MODEL_SUPERVISOR_PATTERN:-^(/bin/)?bash [^ ]*scripts/run_model_server\.sh }"
# A listener on a server port whose command matches this is one of our mlx servers left without its supervisor.
SERVER_CMD_PATTERN="${QUEUE_SERVER_CMD_PATTERN:-mlx_server_capped\.py|mlx_lm}"
# An mlx server of a merged model (the queue merges into runs/merged/); one left after its supervisor died is stopped by
# stop-model-server, so it never holds GPU memory during a training job.
MODEL_PROC_PATTERN="${QUEUE_MODEL_PROC_PATTERN:-mlx_server_capped\.py --model [^ ]*runs/merged/}"
SERVER_WAIT="${QUEUE_SERVER_WAIT:-1200}"
HEALTH_POLL="${QUEUE_HEALTH_POLL:-5}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
QUEUE_TOOLS="${QUEUE_TOOLS:-$ROOT/scripts/queue_tools.py}"
SERVER_OUT_DIR="${QUEUE_SERVER_OUT_DIR:-$ROOT/logs}"

mkdir -p "$(dirname "$QUEUE_LOG")"

log() {
    local line
    line="[$(date '+%Y-%m-%d %H:%M:%S')] queue: $*"
    echo "$line"
    echo "$line" >> "$QUEUE_LOG"
}

loud() {
    local bar="################################################################################"
    log "$bar"
    local m
    for m in "$@"; do log "$m"; done
    log "$bar"
}

fatal() {  # print a loud reason and exit 78 (used by the helper subcommands)
    loud "FATAL (exit $EXIT_FATAL): $*"
    exit "$EXIT_FATAL"
}

# ---------------------------------------------------------------------------------------------------------------
# Server helpers
# ---------------------------------------------------------------------------------------------------------------

health() {  # health PORT: a 2-token chat request answers (the same check as the supervisors use)
    curl -s --max-time 120 "http://127.0.0.1:$1/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"default_model","messages":[{"role":"user","content":"Say ok."}],"max_tokens":2,"temperature":0}' \
        2>/dev/null | grep -q '"choices"'
}

listener_pids() {  # pids listening on 127.0.0.1:PORT (or any address)
    lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | sort -u
}

is_our_server() {  # is_our_server PID: the process is one of our mlx servers
    ps -p "$1" -o command= 2>/dev/null | grep -Eq "$SERVER_CMD_PATTERN"
}

wait_healthy() {  # wait_healthy PORT WHAT: up to SERVER_WAIT seconds
    local port="$1" what="$2" waited=0
    while [ "$waited" -lt "$SERVER_WAIT" ]; do
        if health "$port"; then
            log "$what answers on port $port"
            return 0
        fi
        sleep "$HEALTH_POLL"
        waited=$((waited + HEALTH_POLL))
    done
    log "$what did not answer on port $port within $SERVER_WAIT s"
    return 1
}

kill_and_wait() {  # kill_and_wait SECONDS PID...: TERM, wait, then KILL whatever is left
    local secs="$1"
    shift
    [ "$#" -gt 0 ] || return 0
    kill -TERM "$@" 2>/dev/null
    local t=0 alive p
    while [ "$t" -lt "$secs" ]; do
        alive=""
        for p in "$@"; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
        [ -z "$alive" ] && return 0
        sleep 1
        t=$((t + 1))
    done
    for p in "$@"; do kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null; done
    return 0
}

stop_supervisor() {  # stop_supervisor PID: the supervisor first, then the server (and the sleep/curl) it started
    local sup="$1" kids
    kids="$(pgrep -P "$sup" 2>/dev/null | tr '\n' ' ')"  # read before the supervisor goes (then they are orphans)
    log "stopping supervisor $sup and its children: ${kids:-none}"
    kill -TERM "$sup" 2>/dev/null
    # shellcheck disable=SC2086
    kill_and_wait 30 $kids
    kill_and_wait 90 "$sup"
}

free_port() {  # free_port PORT WHAT: stop an unsupervised mlx server on PORT; 78 if a foreign program holds it
    local port="$1" what="$2" pids p
    pids="$(listener_pids "$port")"
    [ -z "$pids" ] && return 0
    for p in $pids; do
        if is_our_server "$p"; then
            log "an mlx server without a supervisor (pid $p) holds port $port; stopping it"
            kill_and_wait 30 "$p"
        else
            fatal "port $port ($what) is held by another program (pid $p: $(ps -p "$p" -o command= | cut -c1-120))"
        fi
    done
    local t=0
    while [ -n "$(listener_pids "$port")" ] && [ "$t" -lt 60 ]; do sleep 1; t=$((t + 1)); done
    [ -z "$(listener_pids "$port")" ] || fatal "port $port ($what) is still in use after stopping its server"
}

detach() {  # detach OUTFILE CMD...: start CMD with nohup in its own process group (it outlives the job and the queue)
    local out="$1"
    shift
    mkdir -p "$(dirname "$out")"
    ( set -m; nohup "$@" >> "$out" 2>&1 < /dev/null & )
}

response_supervisors() {
    pgrep -f "$RESPONSE_SUPERVISOR_PATTERN" 2>/dev/null | tr '\n' ' '
}

cmd_start_server() {
    [ -x "$RESPONSE_SERVER_SCRIPT" ] || [ -f "$RESPONSE_SERVER_SCRIPT" ] || fatal "missing $RESPONSE_SERVER_SCRIPT"
    local sups
    sups="$(response_supervisors)"
    if [ -n "${sups// /}" ]; then
        log "response server supervisor already running (pid ${sups% }); reusing it"
    else
        free_port "$RESPONSE_PORT" "response server"
        log "starting the response server: nohup $RESPONSE_SERVER_SCRIPT $RESPONSE_PORT $RESPONSE_CONC"
        detach "$SERVER_OUT_DIR/response_supervisor.out" /bin/bash "$RESPONSE_SERVER_SCRIPT" "$RESPONSE_PORT" "$RESPONSE_CONC"
    fi
    wait_healthy "$RESPONSE_PORT" "response server" || return 1
}

cmd_stop_server() {
    local sups s
    sups="$(response_supervisors)"
    for s in $sups; do stop_supervisor "$s"; done
    free_port "$RESPONSE_PORT" "response server"
    log "response server stopped (port $RESPONSE_PORT is free)"
}

model_supervisors() {  # model_supervisors [PORT]: "pid model port" lines
    local p cmd
    for p in $(pgrep -f "$MODEL_SUPERVISOR_PATTERN" 2>/dev/null); do
        cmd="$(ps -p "$p" -o command= 2>/dev/null)" || continue
        # command: /bin/bash <script> MODEL PORT [CONC]
        set -- $cmd
        [ "$#" -ge 4 ] || continue
        if [ -z "${MODEL_PORT_FILTER:-}" ] || [ "$4" = "$MODEL_PORT_FILTER" ]; then
            echo "$p $3 $4"
        fi
    done
}

cmd_start_model_server() {
    local model="${1:-}" port="${2:-}" conc="${3:-32}"
    [ -n "$model" ] && [ -n "$port" ] || fatal "usage: run_queue.sh start-model-server MODEL_DIR PORT [CONC]"
    [ -e "$model" ] || fatal "model folder $model does not exist (merge it first: scripts/queue_tools.py merge)"
    [ "$port" != "$RESPONSE_PORT" ] || fatal "port $port is the base response server's port; use another one"
    local line pid m reuse=""
    while read -r pid m _; do
        [ -n "$pid" ] || continue
        if [ "$m" = "$model" ]; then
            reuse="$pid"
        else
            log "port $port serves another model ($m); stopping it"
            stop_supervisor "$pid"
        fi
    done < <(MODEL_PORT_FILTER="$port" model_supervisors)
    if [ -n "$reuse" ]; then
        log "model server for $model already running on port $port (supervisor $reuse); reusing it"
    else
        free_port "$port" "model server"
        log "starting the model server: nohup $MODEL_SERVER_SCRIPT $model $port $conc"
        detach "$SERVER_OUT_DIR/model_supervisor_${port}.out" /bin/bash "$MODEL_SERVER_SCRIPT" "$model" "$port" "$conc"
    fi
    wait_healthy "$port" "model server ($model)" || return 1
}

cmd_stop_model_server() {
    local port="${1:-}" pid m p ports=""
    while read -r pid m p; do
        [ -n "$pid" ] || continue
        stop_supervisor "$pid"
        ports="$ports $p"
    done < <(MODEL_PORT_FILTER="$port" model_supervisors)
    if [ -z "$port" ]; then
        # every model server: also one whose supervisor is gone (it would hold GPU memory during a training job)
        local orphans
        orphans="$(pgrep -f "$MODEL_PROC_PATTERN" 2>/dev/null | tr '\n' ' ')"
        if [ -n "${orphans// /}" ]; then
            log "stopping model servers without a supervisor: $orphans"
            # shellcheck disable=SC2086
            kill_and_wait 30 $orphans
        fi
    else
        ports="$ports $port"
    fi
    for p in $(echo "$ports" | tr ' ' '\n' | sort -u); do free_port "$p" "model server"; done
    log "model server(s) stopped${port:+ (port $port)}"
}

cmd_training_servers() {
    local cfg="${1:-}" rc
    [ -n "$cfg" ] || fatal "usage: run_queue.sh training-servers CONFIG"
    cmd_stop_model_server
    "$PYTHON_BIN" "$QUEUE_TOOLS" needs-response-server "$cfg"
    rc=$?
    case "$rc" in
        0) cmd_start_server ;;
        1) cmd_stop_server ;;
        *) exit "$rc" ;;
    esac
}

cmd_require() {
    local missing="" p
    for p in "$@"; do [ -e "$p" ] || missing="$missing $p"; done
    [ -z "$missing" ] || fatal "missing:$missing (this job needs it; fix the setup, then start the queue again)"
}

# ---------------------------------------------------------------------------------------------------------------
# The queue file
# ---------------------------------------------------------------------------------------------------------------

NAMES=()
CMDS=()

add_job() {
    local s="$1" name cmd i re_name='^[A-Za-z0-9_.-]+$'
    s="${s#"${s%%[![:space:]]*}"}"
    name="${s%%[[:space:]]*}"
    cmd="${s#"$name"}"
    cmd="${cmd#"${cmd%%[![:space:]]*}"}"
    if ! [[ $name =~ $re_name ]]; then
        echo "queue file $QUEUE_FILE: bad job name '$name' (letters, digits, _ . - only)" >&2
        return 2
    fi
    if [ -z "$cmd" ]; then
        echo "queue file $QUEUE_FILE: job $name has no command" >&2
        return 2
    fi
    for i in "${NAMES[@]+"${NAMES[@]}"}"; do
        if [ "$i" = "$name" ]; then
            echo "queue file $QUEUE_FILE: job name $name appears twice" >&2
            return 2
        fi
    done
    NAMES+=("$name")
    CMDS+=("$cmd")
}

load_jobs() {  # one job per line: NAME COMMAND; a line ending in "\" continues on the next; "#" lines are comments
    NAMES=()
    CMDS=()
    [ -f "$QUEUE_FILE" ] || { echo "no queue file $QUEUE_FILE" >&2; return 2; }
    local line buf="" cont=0 trimmed re_cont='\\[[:space:]]*$'
    while IFS= read -r line || [ -n "$line" ]; do
        if [ "$cont" -eq 0 ]; then
            trimmed="${line#"${line%%[![:space:]]*}"}"
            case "$trimmed" in ''|'#'*) continue ;; esac
        fi
        if [[ $line =~ $re_cont ]]; then
            buf+="${line%\\*} "
            cont=1
            continue
        fi
        buf+="$line"
        cont=0
        add_job "$buf" || return 2
        buf=""
    done < "$QUEUE_FILE"
    if [ "$cont" -eq 1 ] && [ -n "$buf" ]; then add_job "$buf" || return 2; fi
    return 0
}

estimate_of() {  # the "# GPU ..." note at the end of a job's command, if any
    case "$1" in *"# GPU"*) echo "GPU${1##*# GPU}" ;; *) echo "" ;; esac
}

# ---------------------------------------------------------------------------------------------------------------
# State files (never deleted; overwritten through a temporary file and a rename)
# ---------------------------------------------------------------------------------------------------------------

stamp() { date -r "$1" '+%Y-%m-%d %H:%M:%S'; }

write_state() {  # write_state done|failed NAME CODE ATTEMPTS START END [NOTE]
    local kind="$1" name="$2" code="$3" attempts="$4" start="$5" end="$6" note="${7:-}"
    local f="$STATE_DIR/$name.$kind" tmp="$STATE_DIR/.$name.$kind.tmp"
    {
        echo "name=$name"
        echo "state=$kind"
        echo "exit_code=$code"
        echo "attempts=$attempts"
        echo "started=$(stamp "$start")"
        echo "ended=$(stamp "$end")"
        echo "seconds=$((end - start))"
        echo "log=$JOB_LOG_DIR/$name.log"
        if [ -n "$note" ]; then echo "note=$note"; fi
    } > "$tmp" && mv -f "$tmp" "$f" || log "WARNING: could not write $f"
}

set_status() {
    local tmp="$STATE_DIR/.runner_status.tmp"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" > "$tmp" && mv -f "$tmp" "$STATE_DIR/runner_status"
}

runner_alive() {  # prints the pid of a live runner for this state dir
    local f="$STATE_DIR/runner.pid" old
    [ -f "$f" ] || return 1
    old="$(cat "$f" 2>/dev/null)"
    [ -n "$old" ] && [ "$old" != "$$" ] && kill -0 "$old" 2>/dev/null \
        && ps -p "$old" -o command= 2>/dev/null | grep -q "run_queue.sh" && echo "$old"
}

# ---------------------------------------------------------------------------------------------------------------
# Waiting for the GPU
# ---------------------------------------------------------------------------------------------------------------

busy_pids() {
    [ -n "$BUSY_PATTERN" ] || return 1
    pgrep -f "$BUSY_PATTERN" 2>/dev/null
}

busy_desc() {
    local p out=""
    for p in $(busy_pids); do out="$out [$p: $(ps -p "$p" -o command= 2>/dev/null | cut -c1-110)]"; done
    echo "${out:- none}"
}

child=""
CURRENT_JOB=""
CURRENT_ATTEMPT=0
CURRENT_START=0

pause() {  # pause SECONDS, interruptible by the stop signal
    sleep "$1" &
    child=$!
    wait "$child"
    child=""
}

wait_for_live_run() {
    [ -n "$WAIT_DONE_FILE" ] || return 0
    local last=0 now
    while :; do
        if [ -f "$WAIT_DONE_FILE" ] && [ -z "$(busy_pids)" ]; then
            log "the live run has finished ($WAIT_DONE_FILE exists, no GPU process running)"
            return 0
        fi
        now="$(date +%s)"
        if [ $((now - last)) -ge "$WAIT_LOG_EVERY" ]; then
            if [ -n "$(busy_pids)" ]; then
                log "waiting for the live run (${WAIT_DONE_FILE#"$ROOT"/} $( [ -f "$WAIT_DONE_FILE" ] && echo exists || echo 'not there yet'); running:$(busy_desc))"
            else
                log "WARNING: waiting for ${WAIT_DONE_FILE#"$ROOT"/}, but no training process is running: the live run may have stopped (look at logs/train_restarts.log)"
            fi
            set_status "waiting for the live run to finish (${WAIT_DONE_FILE#"$ROOT"/})"
            last="$now"
        fi
        pause "$POLL"
    done
}

wait_for_gpu_free() {
    local last=0 now
    while [ -n "$(busy_pids)" ]; do
        now="$(date +%s)"
        if [ $((now - last)) -ge "$WAIT_LOG_EVERY" ]; then
            log "waiting before the next job: a GPU process is still running:$(busy_desc)"
            set_status "waiting for a GPU process to end before the next job"
            last="$now"
        fi
        pause "$POLL"
    done
}

# ---------------------------------------------------------------------------------------------------------------
# Running jobs
# ---------------------------------------------------------------------------------------------------------------

on_signal() {
    trap '' INT TERM
    log "stop signal received"
    if [ -n "$child" ]; then
        log "stopping the running process group $child (job ${CURRENT_JOB:-none}); jobs are resumable"
        kill -TERM -- "-$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null
        local t=0
        while kill -0 -- "-$child" 2>/dev/null && [ "$t" -lt "$STOP_GRACE" ]; do sleep 1; t=$((t + 1)); done
        kill -KILL -- "-$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    if [ -n "$CURRENT_JOB" ]; then
        echo "attempt=$CURRENT_ATTEMPT started=$(stamp "$CURRENT_START") ended=$(stamp "$(date +%s)") exit=interrupted" \
            >> "$STATE_DIR/$CURRENT_JOB.attempts"
    fi
    set_status "stopped by a signal${CURRENT_JOB:+ during $CURRENT_JOB}; start again with: scripts/run_queue.sh run"
    exit 130
}

run_job() {  # run_job INDEX: 0 done, 78 fatal, 1 failed after the retries
    local name="${NAMES[$1]}" cmd="${CMDS[$1]}" attempt=0 code first_start start end
    local jlog="$JOB_LOG_DIR/$name.log"
    first_start="$(date +%s)"
    while :; do
        attempt=$((attempt + 1))
        wait_for_gpu_free
        start="$(date +%s)"
        CURRENT_JOB="$name"
        CURRENT_ATTEMPT="$attempt"
        CURRENT_START="$start"
        log "job $name: attempt $attempt of $((MAX_RETRIES + 1)) (output: ${jlog#"$ROOT"/})"
        set_status "running $name (attempt $attempt) since $(stamp "$start")"
        echo "===== [$(stamp "$start")] queue job $name, attempt $attempt: $cmd" >> "$jlog"
        QUEUE_JOB_NAME="$name" QUEUE_JOB_ATTEMPT="$attempt" bash -c "$cmd" >> "$jlog" 2>&1 < /dev/null &
        child=$!
        wait "$child"
        code=$?
        child=""
        end="$(date +%s)"
        echo "===== [$(stamp "$end")] exit code $code" >> "$jlog"
        echo "attempt=$attempt started=$(stamp "$start") ended=$(stamp "$end") exit=$code" >> "$STATE_DIR/$name.attempts"
        CURRENT_JOB=""
        if [ "$code" -eq 0 ]; then
            write_state done "$name" 0 "$attempt" "$first_start" "$end"
            log "job $name: done in $((end - start)) s (attempt $attempt)"
            return 0
        fi
        if [ "$code" -eq "$EXIT_FATAL" ]; then
            write_state failed "$name" "$code" "$attempt" "$first_start" "$end" "fatal setup error (exit 78), not retried"
            loud "QUEUE STOPPED: job $name exited with code 78 (fatal setup error: a rejected key, a missing file or" \
                 "export, a config that breaks an owner decision). Later jobs were NOT run. The reason is at the end" \
                 "of ${jlog#"$ROOT"/} (look for FATAL). Fix it, then start the queue again: done jobs are skipped and" \
                 "$name runs again (it resumes)."
            set_status "STOPPED: $name exited 78 (fatal setup error); see ${jlog#"$ROOT"/}, fix it, start the queue again"
            return "$EXIT_FATAL"
        fi
        if [ "$attempt" -gt "$MAX_RETRIES" ]; then
            write_state failed "$name" "$code" "$attempt" "$first_start" "$end" "failed $attempt times"
            loud "QUEUE STOPPED: job $name failed $attempt times (last exit code $code). Later jobs were NOT run." \
                 "Look at ${jlog#"$ROOT"/}, fix the cause, then start the queue again (done jobs are skipped)."
            set_status "STOPPED: $name failed $attempt times (exit $code); see ${jlog#"$ROOT"/}"
            return 1
        fi
        log "job $name: exit code $code; retry $attempt of $MAX_RETRIES in $RETRY_SLEEP s"
        set_status "waiting $RETRY_SLEEP s to retry $name (exit $code)"
        pause "$RETRY_SLEEP"
    done
}

preflight() {  # warn now about files that later jobs `require` and that do not exist yet (not fatal here)
    local i name cmd req p whole re_req='run_queue\.sh[[:space:]]+require[[:space:]]+([^&;|#]*)'
    for i in "${!NAMES[@]}"; do
        name="${NAMES[$i]}"
        [ -f "$STATE_DIR/$name.done" ] && continue
        cmd="${CMDS[$i]}"
        while [[ $cmd =~ $re_req ]]; do
            whole="${BASH_REMATCH[0]}"
            req="${BASH_REMATCH[1]}"
            for p in $req; do
                [ -e "$p" ] || log "note: job $name needs $p, which does not exist yet"
            done
            cmd="${cmd#*"$whole"}"
        done
    done
}

cmd_run() {
    mkdir -p "$STATE_DIR" "$JOB_LOG_DIR"
    load_jobs || exit 2
    local other
    other="$(runner_alive)"
    if [ -n "$other" ]; then
        echo "another queue runner is already running (pid $other); not starting a second one" >&2
        exit 1
    fi
    echo "$$" > "$STATE_DIR/runner.pid"
    trap on_signal INT TERM
    if [ -n "$CAFFEINATE" ] && command -v "$CAFFEINATE" >/dev/null 2>&1; then
        "$CAFFEINATE" -i -w "$$" &  # keeps the Mac awake for as long as this runner is alive
    fi
    set -m  # every job gets its own process group, so a stop reaches all of its processes
    log "queue runner started (pid $$): ${#NAMES[@]} jobs in ${QUEUE_FILE#"$ROOT"/}"
    local wired
    wired="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null)"
    if [ "${wired:-}" != "$EXPECTED_WIRED_MB" ]; then
        log "WARNING: iogpu.wired_limit_mb is '${wired:-unknown}', not $EXPECTED_WIRED_MB (it resets on reboot; the owner raises it with: sudo sysctl iogpu.wired_limit_mb=$EXPECTED_WIRED_MB)"
    fi
    preflight
    wait_for_live_run
    local i name rc
    for i in "${!NAMES[@]}"; do
        name="${NAMES[$i]}"
        if [ -f "$STATE_DIR/$name.done" ]; then
            log "job $name: done before, skipped"
            continue
        fi
        if [ -f "$STATE_DIR/$name.failed" ]; then
            log "job $name: failed before ($(grep '^exit_code=' "$STATE_DIR/$name.failed")); running it again"
        fi
        run_job "$i"
        rc=$?
        [ "$rc" -eq 0 ] || exit "$rc"
    done
    log "queue finished: all ${#NAMES[@]} jobs are done"
    set_status "finished: all ${#NAMES[@]} jobs are done"
    exit 0
}

cmd_status() {
    load_jobs || exit 2
    local pid i name st est
    pid="$(runner_alive)"
    echo "runner: ${pid:+running (pid $pid)}${pid:-not running}"
    [ -f "$STATE_DIR/runner_status" ] && echo "last status: $(cat "$STATE_DIR/runner_status")"
    for i in "${!NAMES[@]}"; do
        name="${NAMES[$i]}"
        if [ -f "$STATE_DIR/$name.done" ]; then
            st="done ($(grep '^ended=' "$STATE_DIR/$name.done" | cut -d= -f2))"
        elif [ -f "$STATE_DIR/$name.failed" ]; then
            st="FAILED ($(grep '^exit_code=' "$STATE_DIR/$name.failed"))"
        else
            st="pending"
        fi
        est="$(estimate_of "${CMDS[$i]}")"
        printf '%-22s %-34s %s\n' "$name" "$st" "$est"
    done
}

cmd_show() {
    load_jobs || exit 2
    local i found=0
    for i in "${!NAMES[@]}"; do
        if [ -z "${1:-}" ] || [ "${NAMES[$i]}" = "$1" ]; then
            printf '%s\t%s\n' "${NAMES[$i]}" "${CMDS[$i]}"
            found=1
        fi
    done
    [ "$found" -eq 1 ] || { echo "no job named ${1:-}" >&2; exit 2; }
}

sub="${1:-run}"
[ "$#" -gt 0 ] && shift
case "$sub" in
    run) cmd_run ;;
    status) cmd_status ;;
    show) cmd_show "$@" ;;
    start-server) cmd_start_server ;;
    stop-server) cmd_stop_server ;;
    start-model-server) cmd_start_model_server "$@" ;;
    stop-model-server) cmd_stop_model_server "$@" ;;
    training-servers) cmd_training_servers "$@" ;;
    require) cmd_require "$@" ;;
    *) echo "unknown subcommand '$sub' (run, status, show, start-server, stop-server, start-model-server, stop-model-server, training-servers, require)" >&2
       exit 2 ;;
esac
