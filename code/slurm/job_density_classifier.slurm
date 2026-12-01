#!/bin/bash
# Step 4: density estimator (SmolVLM vision encoder + head): trains on train, selects
# the epoch on val, tests on test. Writes density_classifier/ and results_density_classifier/.
#SBATCH --job-name=vista_density_classifier
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python density_classifier.py || exit 1
echo "Finished $(date)"
