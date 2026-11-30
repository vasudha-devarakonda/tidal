#!/bin/bash
# final_analysis.sh: analyze the runs of a mother_script.sh session.
#
#   ./final_analysis.sh                         the newest session in mother_runs/
#   ./final_analysis.sh mother_runs/<time>      that session (or its runs.txt)
#
# The session's runs.txt lists one run per line ("fifo <dir>", "mm0 <dir>", "mm1 <dir>").
#   1. fifo-slurm/slurm_analyze_run.py on each run folder -> <run dir>/analysis/
#      (summary.json, CSV tables, submitted/queue/gpu_mem/gpu_jobs plots)
#   2. analysis/compare_fifo_mm.ipynb executed with COMPARE_RUNS=<runs.txt>, saved as
#      <session>/compare_fifo_mm.ipynb (needs nbconvert in $PY's env; skipped otherwise)
# Output: <session>/analysis.log; progress lines on stdout (mother.log when
# mother_script.sh runs it as its last step). Runs are only read, never changed.
#
#   PY=~/anaconda3/envs/pytorch_mm/bin/python
set -u
TIDAL="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${PY:-$HOME/anaconda3/envs/pytorch_mm/bin/python}"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

arg="${1:-}"
if [[ -z "$arg" ]]; then
  session="$(ls -d "$TIDAL"/mother_runs/20* 2>/dev/null | tail -1)"
  [[ -n "$session" ]] || { echo "no session in $TIDAL/mother_runs/"; exit 1; }
elif [[ -f "$arg" ]]; then
  session="$(cd "$(dirname "$arg")" && pwd)"
else
  session="$(cd "$arg" 2>/dev/null && pwd)" || { echo "no such session: $arg"; exit 1; }
fi
runs="$session/runs.txt"
[[ -f "$runs" ]] || { echo "no runs.txt in $session"; exit 1; }
cd "$TIDAL" || exit 1

log "analysis of $session"
n=0 failed=0
while read -r step dir; do
  [[ -n "${dir:-}" ]] || continue
  if [[ ! -f "$dir/jobs.csv" ]]; then
    log "  skipped $step: no jobs.csv in $dir"
    continue
  fi
  if "$PY" fifo-slurm/slurm_analyze_run.py "$dir" >> "$session/analysis.log" 2>&1; then
    log "  analyzed $step: $dir/analysis/"
    n=$((n + 1))
  else
    log "  slurm_analyze_run.py failed for $dir (see $session/analysis.log)"
    failed=$((failed + 1))
  fi
done < "$runs"
grep -q '^fifo ' "$runs" ||
  log "  no FIFO run in runs.txt: the notebook compares with the newest FIFO run in fifo-slurm/runs/"

jupyter="$(dirname "$PY")/jupyter"
if [[ -x "$jupyter" ]] && "$jupyter" nbconvert --version >/dev/null 2>&1; then
  # The notebook reads the run folders from runs.txt (COMPARE_RUNS) instead of picking the latest.
  if COMPARE_RUNS="$runs" "$jupyter" nbconvert --to notebook --execute \
      --output-dir "$session" analysis/compare_fifo_mm.ipynb >> "$session/analysis.log" 2>&1; then
    log "  notebook executed: $session/compare_fifo_mm.ipynb"
  else
    log "  notebook execution failed (see $session/analysis.log); open analysis/compare_fifo_mm.ipynb with COMPARE_RUNS=$runs"
    failed=$((failed + 1))
  fi
else
  log "  nbconvert not available: open analysis/compare_fifo_mm.ipynb with COMPARE_RUNS=$runs"
fi
log "analysis done: $n run(s) analyzed, $failed failure(s)"
(( failed == 0 ))
