#!/bin/bash
# Reset Slurm job IDs back to 1 and remove *.out in this folder.
#   ./reset_job_ids.sh          refuses if any jobs are queued or running
#   ./reset_job_ids.sh --kill   cancels ALL jobs on the node first, then resets
set -e
if [ "$1" = "--kill" ] && [ -n "$(squeue -h)" ]; then
    echo "Cancelling all jobs..."; squeue
    sudo scancel --full $(squeue -h -o %i)
    while [ -n "$(squeue -h)" ]; do sleep 1; done   # wait until they're gone
fi
if [ -n "$(squeue -h)" ]; then
    echo "Jobs still in queue - not resetting:"; squeue; exit 1
fi
# remove old job output files in this folder (runs/ folders are kept)
cd "$(dirname "$0")"
rm -f ./*.out
echo "Removed *.out in $(pwd)"

sudo systemctl stop slurmctld
sudo rm -f /var/spool/slurmctld/job_state /var/spool/slurmctld/job_state.old
sudo find /var/spool/slurmctld/hash.* -mindepth 1 -delete   # old job scripts
sudo systemctl start slurmctld
sleep 2
echo "Slurm job IDs reset - next job will be 1"
