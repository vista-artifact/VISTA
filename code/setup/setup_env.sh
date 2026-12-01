#!/bin/bash
# One-time setup of the VISTA Python environment (conda, Python 3.11, CUDA 12.6 wheels) on a Linux
# GPU machine or cluster login node:
#     bash code/setup/setup_env.sh
# Takes ~15-20 min. Safe to re-run: it skips what already exists.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

BASE=${VISTA_BASE:-$HOME/vista_base}     # must match env_vista.sh
mkdir -p "$BASE/envs" "$BASE/hf_cache" "$BASE/.cache"

# 1. Miniforge (conda), inside BASE
if [ ! -d "$BASE/miniforge3" ]; then
    cd "$BASE"
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash Miniforge3-Linux-x86_64.sh -b -p "$BASE/miniforge3"
    rm Miniforge3-Linux-x86_64.sh
    cd - > /dev/null
fi
source "$BASE/miniforge3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$BASE/.cache/conda_pkgs
export PIP_CACHE_DIR=$BASE/.cache/pip

# 2. The environment
if [ ! -d "$BASE/envs/vista" ]; then
    conda create -y -p "$BASE/envs/vista" python=3.11
fi
conda activate "$BASE/envs/vista"

# 3. PyTorch with CUDA, then everything else
pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r "$HERE/requirements_vista.txt"

python -c "import torch, transformers, peft, torchao; print('OK  torch', torch.__version__, '| CUDA build', torch.version.cuda, '| transformers', transformers.__version__)"
echo "Environment ready at $BASE/envs/vista"
