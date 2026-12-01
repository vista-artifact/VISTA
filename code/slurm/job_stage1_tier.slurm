#!/bin/bash
# Step 1: Stage 1 captioner. LoRA training on the bf16 base (every target starts with
# "DENSITY: <tier>."), then evaluation of bf16 + adapter: CLIP score, tier accuracy, latency.
# Writes smolvlm-uav-results-tier/ and results_tier/.
#SBATCH --job-name=vista_stage1_tier
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python SmolVLM_withDataSplit.py || exit 1
echo "Finished $(date)"
