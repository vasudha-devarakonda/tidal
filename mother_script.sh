#!/bin/bash
# mother_script.sh: run the FIFO-vs-mm comparison end to end, detached from the terminal.
#
#   ./mother_script.sh            start in the background and return; keeps running after the
#                                 terminal closes (new session via setsid, SIGHUP ignored via nohup)
#   ./mother_script.sh status     is it running, which step, last log lines
#   ./mother_script.sh stop       stop it: the current replay, its Slurm jobs / mm jobs and orchestrators
#   ./mother_script.sh --dry-run  print the steps without running anything
#
# Steps, one after the other, on the same schedule ($SCHEDULE):
#   1. FIFO:  fifo-slurm/replay_workload.py <schedule> -max-windows $WINDOWS -python <pytorch_mm python>
#   1b. FIFO static_hook: the same on $STATIC_HOOK_SCHEDULE, the schedule's static_hook version
#             (fifo-slurm/workloads/make_static_hook_schedule.py): every job trains its
#             models/*_hooked.py copy (-saved-tensor-hooks), with the shards that copy needs
#   2. mm:    tidal-mm/replay_mm.py <schedule> -max-windows $WINDOWS -mode M   for each M in $MM_MODES
#             (memory-aware admission, the default)
#   3. final_analysis.sh <session>: slurm_analyze_run.py on every run folder, and
#      analysis/compare_fifo_mm.ipynb executed into the session folder (if nbconvert is
#      installed). Run ./final_analysis.sh [session] on its own to redo the analysis.
# Before each step it waits until the Slurm queue, the GPUs and the mm ports are free.
#
# Settings (environment variables):
#   SCHEDULE=tasks_window300s_div10_day1-Sun_1days_seed0
#                     the workload: a folder in fifo-slurm/workloads/schedules/, or a path to any
#                     folder in the same format (window_NNN.json files, as generate_workload.py
#                     writes them). With mm, tidal-mm/floors.json must have a floor for each of
#                     its job types (tidal-mm/measure_floors.py).
#   STATIC_HOOK_SCHEDULE=tasks_window300s_div10_day1-Sun_1days_seed0_updated_final_static_hook_50pct
#                     the static_hook schedule for step 1b (a folder name or path, as SCHEDULE),
#                     independent of SCHEDULE
#   WINDOWS=10        windows per replay (window_000 .. window_<WINDOWS-1>)
#   MM_MODES="0 1"    orchestrator modes to run, in order (0 equal shares, 1 proportional)
#   PLACEMENT=shards  mm GPU placement (replay_mm.py -placement): shards (least shards in use,
#                     like Slurm), work (least remaining work), jobs, or round-robin
#   PY=~/anaconda3/envs/pytorch_mm/bin/python
#
# Everything a session writes goes to mother_runs/<start time>/:
#   mother.log                 what ran, when, exit codes, the run folders
#   fifo.log, fifo_static_hook.log, mm<M>.log   each replay's console output
#   runs.txt                   step -> run folder (fifo-slurm/runs/..., tidal-mm/runs/...)
#   compare_fifo_mm.ipynb      the comparison notebook, executed (if possible)
set -u
TIDAL="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
SELF="$TIDAL/mother_script.sh"
PY="${PY:-$HOME/anaconda3/envs/pytorch_mm/bin/python}"
WINDOWS="${WINDOWS:-10}"
MM_MODES="${MM_MODES-0 1}"   # MM_MODES="" runs no mm (FIFO only)
PLACEMENT="${PLACEMENT:-shards}"
SCHEDULE="${SCHEDULE:-tasks_window300s_div10_day1-Sun_1days_seed0}"
# A bare name is a folder in fifo-slurm/workloads/schedules/; anything else is a path.
[[ "$SCHEDULE" == */* ]] || SCHEDULE="$TIDAL/fifo-slurm/workloads/schedules/$SCHEDULE"
SCHEDULE="$(readlink -f "$SCHEDULE" 2>/dev/null || echo "$SCHEDULE")"
STATIC_HOOK_SCHEDULE="${STATIC_HOOK_SCHEDULE:-tasks_window300s_div10_day1-Sun_1days_seed0_updated_final_static_hook_50pct}"
[[ "$STATIC_HOOK_SCHEDULE" == */* ]] || STATIC_HOOK_SCHEDULE="$TIDAL/fifo-slurm/workloads/schedules/$STATIC_HOOK_SCHEDULE"
STATIC_HOOK_SCHEDULE="$(readlink -f "$STATIC_HOOK_SCHEDULE" 2>/dev/null || echo "$STATIC_HOOK_SCHEDULE")"
SESSIONS="$TIDAL/mother_runs"
PIDFILE="$SESSIONS/mother.pid"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

running_pid() {
  [[ -f "$PIDFILE" ]] || return 1
  local pid; pid="$(cat "$PIDFILE")"
  kill -0 "$pid" 2>/dev/null && echo "$pid"
}

# wait_idle: until no Slurm jobs of ours, no GPU processes and no mm ports are in use.
wait_idle() {
  local n=0
  while :; do
    local q g p
    q="$(squeue -h -u "$(id -u)" 2>/dev/null | wc -l)"
    g="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)"
    p="$(ss -ltn 2>/dev/null | grep -c ':124[0-9][0-9] ')"
    [[ "$q" == 0 && "$g" == 0 && "$p" == 0 ]] && return 0
    (( n % 10 == 0 )) && log "waiting for an idle node: $q Slurm jobs, $g GPU processes, $p mm ports"
    n=$((n + 1)); sleep 30
  done
}

# check_schedule: the schedule exists, has window_*.json files, has at least $WINDOWS
# windows, and (for mm) has a floor in tidal-mm/floors.json for every job type in them.
# Runs before the session starts, so a bad SCHEDULE fails here, not hours later.
check_schedule() {
  if [[ ! -f "$STATIC_HOOK_SCHEDULE/window_000.json" ]] || ! grep -q '"saved_tensor_hooks": true' "$STATIC_HOOK_SCHEDULE/window_000.json"; then
    echo "STATIC_HOOK_SCHEDULE: $STATIC_HOOK_SCHEDULE is not a static_hook schedule (make it with"
    echo "  fifo-slurm/workloads/make_static_hook_schedule.py <base schedule> <profile csv>)"
    return 1
  fi
  SCHEDULE="$SCHEDULE" WINDOWS="$WINDOWS" MM_MODES="$MM_MODES" FLOORS="$TIDAL/tidal-mm/floors.json" \
  "$PY" - <<'PYEOF' 2>&1 | grep -v "is set to\|^Pytorch"
import glob, json, os, sys
sched, n = os.environ["SCHEDULE"], int(os.environ["WINDOWS"])
files = sorted(glob.glob(os.path.join(sched, "window_*.json")))
if not files:
    sys.exit(f"SCHEDULE: no window_*.json in {sched}")
if len(files) < n:
    print(f"WARNING: {sched} has {len(files)} windows, fewer than WINDOWS={n}")
jobs = [j for f in files[:n] for j in json.load(open(f))["jobs"]]
types = sorted({j["job_type"] for j in jobs})
if os.environ["MM_MODES"].strip():
    floors = json.load(open(os.environ["FLOORS"]))["types"]
    missing = [t for t in types if t not in floors]
    if missing:
        sys.exit(f"SCHEDULE: tidal-mm/floors.json has no floor for {missing}; "
                 f"measure them (tidal-mm/measure_floors.py) or run mm with -admission none")
print(f"schedule ok: {os.path.basename(sched)} | {min(n, len(files))} windows, {len(jobs)} jobs, "
      f"types {', '.join(types)}")
PYEOF
  return "${PIPESTATUS[0]}"
}

# run_dir_of LOG: the run folder a replay printed ("run dir: ...").
run_dir_of() { grep -m1 -oP '^run dir: \K\S+' "$1" 2>/dev/null; }

main() {
  local session="$1"
  cd "$TIDAL" || exit 1
  log "session $session | SCHEDULE=$SCHEDULE WINDOWS=$WINDOWS PLACEMENT=$PLACEMENT MM_MODES='$MM_MODES' PY=$PY | pid $$"
  : > "$session/runs.txt"

  # ---- 1. FIFO ----
  # wait_idle
  # log "step 1: FIFO (Slurm), $WINDOWS windows"
  # ( cd fifo-slurm && env -u USE_MM -u USE_MAESTRO -u PYTORCH_CUDA_ALLOC_CONF \
  #     "$PY" -u replay_workload.py "$SCHEDULE" -max-windows "$WINDOWS" -python "$PY" ) > "$session/fifo.log" 2>&1
  # log "step 1 exited $? | run $(run_dir_of "$session/fifo.log")"
  # echo "fifo $(run_dir_of "$session/fifo.log")" >> "$session/runs.txt"

  # ---- 1b. FIFO static_hook ----
  wait_idle
  log "step 1b: FIFO static_hook (Slurm), $WINDOWS windows, $(basename "$STATIC_HOOK_SCHEDULE")"
  ( cd fifo-slurm && env -u USE_MM -u USE_MAESTRO -u PYTORCH_CUDA_ALLOC_CONF \
      "$PY" -u replay_workload.py "$STATIC_HOOK_SCHEDULE" -max-windows "$WINDOWS" -python "$PY" ) \
      > "$session/fifo_static_hook.log" 2>&1
  log "step 1b exited $? | run $(run_dir_of "$session/fifo_static_hook.log")"
  echo "fifo_static_hook $(run_dir_of "$session/fifo_static_hook.log")" >> "$session/runs.txt"

  # ---- 2. mm, one run per mode ----
  # local m
  # for m in $MM_MODES; do
  #   wait_idle
  #   log "step 2: mm -mode $m (memory-aware admission, placement $PLACEMENT), $WINDOWS windows"
  #   ( cd tidal-mm && "$PY" -u replay_mm.py "$SCHEDULE" -max-windows "$WINDOWS" -mode "$m" -admission memory -placement "$PLACEMENT" ) \
  #     > "$session/mm$m.log" 2>&1
  #   log "step 2 (-mode $m) exited $? | run $(run_dir_of "$session/mm$m.log")"
  #   echo "mm$m $(run_dir_of "$session/mm$m.log")" >> "$session/runs.txt"
  # done

  # ---- 3. analysis (final_analysis.sh; also runs on its own) ----
  # log "step 3: analysis"
  # PY="$PY" "$TIDAL/final_analysis.sh" "$session"
  # log "step 3 exited $?"
  # log "done"
}

stop() {
  local pid; pid="$(running_pid)" || { echo "mother_script.sh is not running"; }
  if [[ -n "${pid:-}" ]]; then
    # SIGINT first: the replays then cancel their own Slurm / mm jobs and save their CSVs.
    pkill -INT -u "$(id -u)" -f "replay_workload.py .*-max-windows" 2>/dev/null
    pkill -INT -u "$(id -u)" -f "replay_mm.py .*-max-windows" 2>/dev/null
    sleep 15
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null   # its whole process group
    echo "stopped mother_script.sh (pid $pid)"
  fi
  local ids; ids="$(squeue -h -u "$(id -u)" -o %i 2>/dev/null)"
  [[ -n "$ids" ]] && scancel $ids && echo "cancelled Slurm jobs: $ids"
  "$TIDAL/tidal-mm/stop_mm.sh" >/dev/null 2>&1
  rm -f "$PIDFILE"
}

status() {
  local pid; pid="$(running_pid)" && echo "running (pid $pid)" || echo "not running"
  local last; last="$(ls -d "$SESSIONS"/20* 2>/dev/null | tail -1)"
  [[ -n "$last" ]] || return 0
  echo "session: $last"; tail -5 "$last/mother.log"
  local cur; cur="$(ls -t "$last"/fifo.log "$last"/fifo_static_hook.log "$last"/mm*.log 2>/dev/null | head -1)"
  [[ -n "$cur" ]] && { echo "--- $(basename "$cur")"; tail -3 "$cur"; }
}

case "${1:-start}" in
  __run)     main "$2" ;;
  status)    status ;;
  stop)      stop ;;
  --dry-run)
    check_schedule || exit 1
    echo "schedule: $SCHEDULE"
    # echo "1. FIFO:  (cd fifo-slurm && $PY -u replay_workload.py $SCHEDULE -max-windows $WINDOWS -python $PY)"
    echo "1. FIFO:  skipped (commented out in main())"
    echo "1b. FIFO static_hook:  (cd fifo-slurm && $PY -u replay_workload.py $STATIC_HOOK_SCHEDULE -max-windows $WINDOWS -python $PY)"
    for m in $MM_MODES; do
      echo "2. mm:    (cd tidal-mm && $PY -u replay_mm.py $SCHEDULE -max-windows $WINDOWS -mode $m -admission memory -placement $PLACEMENT)"
    done
    echo "3. analysis:  $TIDAL/final_analysis.sh <session>"
    echo "logs:     $SESSIONS/<start time>/" ;;
  start)
    if pid="$(running_pid)"; then echo "already running (pid $pid); ./mother_script.sh status | stop"; exit 1; fi
    for f in "$PY" "$TIDAL/fifo-slurm/workloads/data/cifar-100-python" "$HOME/pytorch-2.3.0/mm/orchestrator"; do
      [[ -e "$f" ]] || { echo "missing: $f"; exit 1; }
    done
    check_schedule || exit 1
    session="$SESSIONS/$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$session"
    # setsid: own session and process group, no controlling terminal; nohup: ignore SIGHUP.
    setsid nohup "$SELF" __run "$session" > "$session/mother.log" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "started in the background (pid $!); it keeps running after you close the terminal"
    echo "  log:    $session/mother.log"
    echo "  status: $SELF status"
    echo "  stop:   $SELF stop" ;;
  *) echo "usage: $0 [start|status|stop|--dry-run]"; exit 1 ;;
esac


# usage in the past

# SCHEDULE=tasks_window300s_div10_day1-Sun_1days_seed0_updated_final PLACEMENT=work ./mother_script.sh