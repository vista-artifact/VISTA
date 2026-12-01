#!/bin/bash
# Step 3: reference-trained Model 2 / Model 3 with the tier hint (3 seeds each) and the verifier
# baselines (majority class, lexical cosine, tier and count rules, zero-shot SmolLM2-1.7B), latency.
# Writes results_model2_model3_tier/ and saved_cross_encoder_model{2,3}_tier/.
#SBATCH --job-name=vista_stage2_tier
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python Model2Model3BaselinesComparisions.py || exit 1
echo "Finished $(date)"
