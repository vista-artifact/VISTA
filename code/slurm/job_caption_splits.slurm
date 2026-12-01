#!/bin/bash
# Step 7: captions every train / val / test image with the deployed Stage 1, 4 shards in
# parallel. Writes captions_cache/shard{i}of4.csv (released as dataset/deployed_captions/).
#SBATCH --job-name=vista_caption_splits
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out

cd "$SLURM_SUBMIT_DIR"
source setup/env_vista.sh
export HF_HUB_OFFLINE=1
export VISTA_TIER_SOURCE=forced
export VISTA_SHARD=$SLURM_ARRAY_TASK_ID
export VISTA_N_SHARDS=4

echo "Job $SLURM_JOB_ID (shard $VISTA_SHARD) on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun -u python caption_splits.py || exit 1
echo "Finished $(date)"
