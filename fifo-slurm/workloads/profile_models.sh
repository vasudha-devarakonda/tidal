EPOCHS=${1:-2}
BATCH=${2:-32}
shift $(( $# < 2 ? $# : 2 ))
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(resnet152 inceptionv4 googlenet patchdropout stochasticdepth101)

GPU=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$GPU

cd "$(dirname "$(readlink -f "$0")")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rockamte

# warn if something else is already using this GPU (e.g. Slurm jobs)
BUSY=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$BUSY" -gt 0 ] && echo "WARNING: $BUSY process(es) already on GPU $GPU - timings will be off"

mkdir -p profiles logs
STAMP=$(date +%Y%m%d_%H%M%S)
CSV="profiles/profile_e${EPOCHS}_b${BATCH}_${STAMP}.csv"
echo "model,batch_size,epochs,iters_per_epoch,total_iters,total_training_time_s,time_per_iter_s,peak_mem_torch_gb,peak_mem_nvsmi_gb,shards_needed,gpu,status" > "$CSV"

echo "GPU $GPU | epochs=$EPOCHS (full dataset) batch=$BATCH"
echo "Models: ${MODELS[*]}"
echo "CSV: $CSV"

for M in "${MODELS[@]}"; do
    LOG="logs/${M}_b${BATCH}_e${EPOCHS}_${STAMP}.log"
    echo "=== $(date '+%F %T') $M -> $LOG"

    python -u train.py -net "$M" -b "$BATCH" -e "$EPOCHS" -iter-limit -1 -no-eval \
        -filename profiles/train_rows.csv > "$LOG" 2>&1 &
    PID=$!

    # sample this process's GPU memory (MiB) from nvidia-smi until it exits
    PEAK_MIB=0
    while kill -0 $PID 2>/dev/null; do
        m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
            | awk -F', ' -v p=$PID '$1==p{print $2}')
        [ -n "$m" ] && [ "$m" -gt "$PEAK_MIB" ] && PEAK_MIB=$m
        sleep 0.5
    done
    wait $PID; RC=$?

    TT=$(grep -oP 'Total training time: \K[\d.]+' "$LOG")
    PT=$(grep -oP 'Peak GPU memory: \K[\d.]+' "$LOG")
    IPE=$(grep -oP 'Iterations per epoch: \K\d+' "$LOG")
    TOTAL=$(( ${IPE:-0} * EPOCHS ))
    TPI=$( [ -n "$TT" ] && [ "$TOTAL" -gt 0 ] && awk -v t=$TT -v n=$TOTAL 'BEGIN{printf "%.4f", t/n}')
    NV=$(awk -v m=$PEAK_MIB 'BEGIN{printf "%.2f", m/1024}')
    SH=$(awk -v g=$NV 'BEGIN{s=int(g); if (g>s) s++; print s}')
    STATUS=$([ $RC -eq 0 ] && echo ok || (grep -q "out of memory" "$LOG" && echo OOM || echo "failed($RC)"))

    echo "$M,$BATCH,$EPOCHS,$IPE,$TOTAL,$TT,$TPI,$PT,$NV,$SH,$GPU,$STATUS" >> "$CSV"
    echo "    $STATUS | time ${TT}s | peak torch ${PT} GB | peak nvidia-smi ${NV} GB -> ${SH} shards"
done

echo; column -s, -t "$CSV"
echo "Done: $CSV"
