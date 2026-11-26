#!/bin/bash
#SBATCH --job-name=resnet50
#SBATCH --partition=gpu
#SBATCH --gres=shard:2          # default 2 GB; run_parallel.sh overrides this
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=resnet50_%j.out

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rockamte

echo "Job ID: $SLURM_JOB_ID"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"
echo "Python: $(which python)"

nvidia-smi
python resnet50_random.py

echo "Job completed."