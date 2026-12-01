#!/bin/bash
# Links the dataset splits, the final models, the deployed captions and the
# AirCopBench images into code/, where every script expects them (all paths
# in the code are relative to the working directory).
# Usage (from anywhere):  bash code/setup/link_assets.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CODE=$REPO/code
cd "$CODE"

for s in train val test; do
    ln -sfn "$REPO/dataset/splits_clean/AirCop_Text_Telemetry_$s.csv" "AirCop_Text_Telemetry_$s.csv"
    ln -sfn "$REPO/dataset/SceneSplit/AirCop_Text_Telemetry_$s.csv" "AirCop_Text_Telemetry_${s}_before_clean.csv"
done
ln -sfn "$REPO/dataset/splits_clean/removed_parser_errors.csv" removed_parser_errors.csv
[ -d "$REPO/dataset/deployed_captions" ] && ln -sfn "$REPO/dataset/deployed_captions" captions_cache

for m in smolvlm-uav-results-tier density_classifier saved_cross_encoder_model2_mix saved_cross_encoder_model3_l2_mix; do
    if [ -d "$REPO/models/$m" ]; then ln -sfn "$REPO/models/$m" "$m"; else echo "missing models/$m (models/README.md)"; fi
done

if [ -d "$REPO/AirCopBench_Data" ]; then ln -sfn "$REPO/AirCopBench_Data" AirCopBench_Data
else echo "missing AirCopBench_Data/ (images): see dataset/ImagesDescriptions/AirCopDownload.py"; fi
mkdir -p logs
echo "Assets linked into $CODE"
