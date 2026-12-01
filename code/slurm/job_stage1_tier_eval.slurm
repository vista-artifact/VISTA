#!/bin/bash
# Step 1, evaluation only: reuses smolvlm-uav-results-tier/adapter_final (no training).
# Writes results_tier/ (keeps model1_loss_history.json from training).
#SBATCH --job-name=vista_stage1_tier_eval
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1
export VISTA_EVAL_ONLY=1

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python SmolVLM_withDataSplit.py || exit 1
echo "Finished $(date)"
