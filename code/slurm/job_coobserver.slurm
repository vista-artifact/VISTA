#!/bin/bash
# Step 5: peer-check designs against evidence replay (L2): self check only, co-observer tier
# rules, co-observer account alone, joint check without and with L2 training; analytic
# collusion. Writes results_coobserver/, saved_peer_verifier/, saved_cross_encoder_model3_l2/.
#SBATCH --job-name=vista_coobserver
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python coobserver_experiment.py || exit 1
echo "Finished $(date)"
