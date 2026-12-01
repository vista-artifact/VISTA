#!/bin/bash
# Step 2: caption baselines on the test split (zero-shot SmolVLM-256M, Moondream2,
# Qwen2.5-VL-3B): CLIP score, latency. Writes results_baselines/ (start from an empty
# folder: the timing file is appended to).
#SBATCH --job-name=vista_stage1_baselines_clean
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1
export VISTA_BASELINE_RESULTS_DIR=results_baselines

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python Smol_Baselines_Comparisions.py || exit 1
echo "Finished $(date)"
