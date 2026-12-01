"""Downloads the four deployed models (1.5 GB) from the Hugging Face Hub into models/, the layout the code expects.

    pip install huggingface_hub
    python models/download_models.py
"""
import os

from huggingface_hub import snapshot_download

HF_REPO = "Student-vista/VISTA-models"
HERE = os.path.dirname(os.path.abspath(__file__))
snapshot_download(repo_id=HF_REPO, local_dir=HERE, allow_patterns=[f"{m}/**" for m in ['density_classifier', 'smolvlm-uav-results-tier', 'saved_cross_encoder_model2_mix', 'saved_cross_encoder_model3_l2_mix']])
print("Models in", HERE)
