#!/bin/bash
# Step 0: environment check (GPU, packages, data, models) with a tiny run of every GPU step.
# Writes PREFLIGHT_PASSED.
#SBATCH --job-name=vista_preflight
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1          # models come from the cache filled by download_models.py

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
srun -u python preflight_check.py || exit 1
