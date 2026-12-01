# Sourced by every VISTA job (code/slurm/*.slurm):  source setup/env_vista.sh
# Keeps the environment, caches and model downloads together under VISTA_BASE
# (default $HOME/vista_base; must match setup_env.sh).
export VISTA_BASE=${VISTA_BASE:-$HOME/vista_base}
export VISTA_ENV=$VISTA_BASE/envs/vista

export HF_HOME=$VISTA_BASE/hf_cache                 # all Hugging Face models
export PIP_CACHE_DIR=$VISTA_BASE/.cache/pip
export CONDA_PKGS_DIRS=$VISTA_BASE/.cache/conda_pkgs
export TORCHINDUCTOR_CACHE_DIR=$VISTA_BASE/.cache/torchinductor
export TRITON_CACHE_DIR=$VISTA_BASE/.cache/triton

export TOKENIZERS_PARALLELISM=false
export USE_TF=0                                      # transformers: never touch TensorFlow
export MPLBACKEND=Agg                                # plots without a display

source "$VISTA_BASE/miniforge3/etc/profile.d/conda.sh"
conda activate "$VISTA_ENV"
