#!/bin/bash
# Step 6, Stage 1 design step 3 (deployed): the estimator's tier is prefilled and
# the captioner continues after it; also the per-stage latency and GPU memory.
# Writes results_full_pipeline_tier_clfforced/.
#SBATCH --job-name=vista_full_pipeline_tier_clfforced
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1
export VISTA_TIER_SOURCE=forced

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python full_pipeline_test.py || exit 1
echo "Finished $(date)"
