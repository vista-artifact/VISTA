#!/bin/bash
# Step 6, Stage 1 design step 1: the captioner writes its own tier line.
# Writes results_full_pipeline_tier/.
#SBATCH --job-name=vista_full_pipeline_tier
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

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python full_pipeline_test.py || exit 1
echo "Finished $(date)"
