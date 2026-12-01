"""
Downloads every Hugging Face model the VISTA scripts use into $HF_HOME,
so the GPU jobs never depend on internet access from compute nodes
(the jobs run with HF_HUB_OFFLINE=1).

Run once, with internet access, after code/setup/setup_env.sh:
    source code/setup/env_vista.sh
    python code/download_models.py
About 17 GB in total, stored in $VISTA_BASE/hf_cache.
"""
from huggingface_hub import snapshot_download

MODELS = [
    # (repo id, revision, used by)
    ("HuggingFaceTB/SmolVLM-256M-Instruct", None, "Stage 1 model + baseline"),
    ("openai/clip-vit-base-patch32", None, "Stage 1 CLIPScore"),
    ("vikhyatk/moondream2", "2025-06-21", "Stage 1 baseline (pinned in the script)"),
    ("moondream/starmie-v1", None, "Moondream2 tokenizer, fetched by its remote code at load time"),
    ("Qwen/Qwen2.5-VL-3B-Instruct", None, "Stage 1 baseline"),
    ("microsoft/deberta-v3-small", None, "Stage 2 Model 2 / Model 3"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", None, "Stage 2 zero-shot baseline"),
]

for repo, revision, used_by in MODELS:
    print(f"Downloading {repo} ({used_by}) ...", flush=True)
    path = snapshot_download(repo_id=repo, revision=revision)
    print(f"  -> {path}", flush=True)
print("All models cached.")
