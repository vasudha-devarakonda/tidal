#!/bin/bash
# The two mm runs compared with FIFO: 50 windows, memory-aware admission,
# orchestrator -m 0 (equal shares), then -m 1 (proportional). Each run writes its
# own folder in runs/ (..._mm0_memory_<time>, ..._mm1_memory_<time>) and its
# console output to runs/replay_mm<mode>_memory_<time>.log.
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/anaconda3/envs/pytorch_mm/bin/python}
for MODE in 0 1; do
  LOG="runs/replay_mm${MODE}_memory_$(date +%Y%m%d_%H%M%S).log"
  echo "$(date '+%F %T') starting -mode $MODE -> $LOG"
  "$PY" -u replay_mm.py -mode "$MODE" -admission memory "$@" > "$LOG" 2>&1
  echo "$(date '+%F %T') -mode $MODE exited $?"; tail -4 "$LOG"
  ./stop_mm.sh > /dev/null 2>&1   # nothing should be left; make sure before the next run
done
