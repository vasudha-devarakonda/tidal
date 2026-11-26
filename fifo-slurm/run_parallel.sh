#!/bin/bash
NUM_JOBS=${1:-8}
JOB_SCRIPT=${2:-test_gpu.sh}
POLL=${3:-2}
MEM_GB=${4:-2}   # peak GPU memory per job in GB (rounded up) = shards requested

cd "$(dirname "$0")"
RUN_DIR="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
QUEUE_LOG="$RUN_DIR/queue_log.csv"
JOBS_CSV="$RUN_DIR/jobs.csv"
declare -A INFO   # jobid -> "submit|start|end|state|node|gpu"

# ---- submit all jobs back to back ----
JOB_IDS=()
for i in $(seq 1 "$NUM_JOBS"); do
    jid=$(sbatch --parsable --gres=shard:"$MEM_GB" "$JOB_SCRIPT") || { echo "sbatch failed"; exit 1; }
    jid=${jid%%;*}
    JOB_IDS+=("$jid")
    echo "$(date '+%F %T')  submitted job $jid (shard:$MEM_GB)"
done
IDS_CSV=$(IFS=,; echo "${JOB_IDS[*]}")

# ---- poll queue ----
echo "time,pending,running,pending_ids,running_ids" > "$QUEUE_LOG"
printf "\n%-20s %8s %8s\n" "TIME" "PENDING" "RUNNING"
while :; do
    now=$(date '+%F %T')
    out=$(squeue -h -j "$IDS_CSV" -o "%i %t" 2>/dev/null)
    pd_ids=$(awk '$2=="PD"{print $1}' <<<"$out" | paste -sd' ')
    r_ids=$(awk '$2=="R"||$2=="CG"{print $1}' <<<"$out" | paste -sd' ')
    npd=$(wc -w <<<"$pd_ids"); nr=$(wc -w <<<"$r_ids")
    echo "$now,$npd,$nr,$pd_ids,$r_ids" >> "$QUEUE_LOG"
    printf "%-20s %8s %8s\n" "$now" "$npd" "$nr"

    # capture per-job times while slurmctld still has them
    for jid in "${JOB_IDS[@]}"; do
        s=$(scontrol show job -d "$jid" 2>/dev/null) || continue
        [ -z "$s" ] && continue
        get() { grep -oP "(?<=\b$1=)\S+" <<<"$s" | head -1; }
        # GPU index: "IDX:N" form, or the per-GPU shard counts "(0/15,2/15,...)"
        gres=$(grep -oP '\bGRES=shard\S*' <<<"$s" | head -1)
        gpu=$(grep -oP 'IDX:\K[0-9]+' <<<"$gres" | head -1)
        if [ -z "$gpu" ] && [[ "$gres" =~ \(([^\)]*)\) ]]; then
            gpu=$(tr ',' '\n' <<<"${BASH_REMATCH[1]}" | awk -F/ '$1>0{print NR-1; exit}')
        fi
        [ -z "$gpu" ] && gpu=$(cut -d'|' -f6 <<<"${INFO[$jid]}")   # keep last known
        INFO[$jid]="$(get SubmitTime)|$(get StartTime)|$(get EndTime)|$(get JobState)|$(get NodeList)|$gpu"
    done

    [ -z "$out" ] && break
    sleep "$POLL"
done

# ---- summary ----
to_epoch() { [[ "$1" =~ ^[0-9]{4}- ]] && date -d "${1/T/ }" +%s || echo ""; }
echo "jobid,state,node,gpu,shards,submit,start,end,wait_s,run_s" > "$JOBS_CSV"
printf "\n%-7s %-10s %-4s %-19s %-19s %-19s %7s %7s\n" JOBID STATE GPU SUBMIT START END WAIT_s RUN_s
for jid in "${JOB_IDS[@]}"; do
    IFS='|' read -r sub st en state node gpu <<<"${INFO[$jid]}"
    # fallback: GPU printed by the job itself ("Allocated GPUs: N")
    [ -z "$gpu" ] && gpu=$(grep -oP '^Allocated GPUs: \K\S+' "resnet50_${jid}.out" 2>/dev/null)
    se=$(to_epoch "$sub"); ste=$(to_epoch "$st"); ee=$(to_epoch "$en")
    wait=$([ -n "$se" ] && [ -n "$ste" ] && echo $((ste - se)))
    run=$([ -n "$ste" ] && [ -n "$ee" ] && echo $((ee - ste)))
    echo "$jid,$state,$node,$gpu,$MEM_GB,$sub,$st,$en,$wait,$run" >> "$JOBS_CSV"
    printf "%-7s %-10s %-4s %-19s %-19s %-19s %7s %7s\n" "$jid" "$state" "$gpu" "$sub" "$st" "$en" "$wait" "$run"
done
echo -e "\nLogs: $QUEUE_LOG\n      $JOBS_CSV"
