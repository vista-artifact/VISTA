# Deployed models

The weights are hosted on the Hugging Face Hub ([`Student-vista/VISTA-models`](https://huggingface.co/Student-vista/VISTA-models)). Download them here with
`python models/download_models.py`.

The four models of the deployed pipeline, in the layout the code expects
(`bash code/setup/link_assets.sh` links them into `code/`).

| Role in the paper | Folder | Size | Trained by |
|---|---|---|---|
| Density estimator (SmolVLM-256M vision encoder + head, seed 42) | `density_classifier/` | 358 MB | `code/density_classifier.py` |
| Captioner adapter (LoRA rank 16 on SmolVLM-256M-Instruct, tier-first account; the tier is prefilled at inference) | `smolvlm-uav-results-tier/adapter_final/` | 11 MB | `code/SmolVLM_withDataSplit.py` |
| Self check f_s (DeBERTa-v3-small cross-encoder, mix training, seed 42) | `saved_cross_encoder_model2_mix/seed42/` | 552 MB | `code/caption_stage2.py` |
| Peer check f_p (DeBERTa-v3-small cross-encoder, with evidence-replay negatives, mix training, seed 42) | `saved_cross_encoder_model3_l2_mix/seed42/` | 552 MB | `code/caption_stage2.py` |

The captioner adapter needs its base model `HuggingFaceTB/SmolVLM-256M-Instruct`, downloaded
from Hugging Face at first use (the density estimator uses the same backbone and processor).
The two checks include their own weights and tokenizer. Seed 42 is the deployed seed; the
results for seeds 43 and 44 are in `results/results_caption_stage2/`.
