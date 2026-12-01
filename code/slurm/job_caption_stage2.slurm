#!/bin/bash
# Step 8: the deployed checks f_s (Model 2) and f_p (Model 3-L2), mix training (reference
# descriptions + generated accounts), seeds 42-44, scored in the reference and end-to-end
# settings, with the reference-only models as ablation. Needs captions_cache/ (step 7).
# Writes results_caption_stage2/, saved_cross_encoder_model2_mix/, saved_cross_encoder_model3_l2_mix/.
#SBATCH --job-name=vista_caption_stage2
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1

echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python caption_stage2.py || exit 1
echo "Finished $(date)"
