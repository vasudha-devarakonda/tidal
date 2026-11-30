#!/bin/bash
# Stop a replay_mm.py run that was killed uncleanly: its training jobs and orchestrators.
# Only this user's processes started from tidal-mm are touched.
pkill -u "$(id -u)" -f "replay_mm.py" && echo "stopped replay_mm.py"
pkill -u "$(id -u)" -f "tidal-mm/train_mm.py"  && echo "stopped training jobs"
pkill -u "$(id -u)" -f "orchestrator -m [0-2].* -p 124[0-9][0-9]" && echo "stopped orchestrators"
sleep 2
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
