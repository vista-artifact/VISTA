# VISTA code

All scripts run from this folder: they import each other by module name and read and write
paths relative to the working directory. `bash setup/link_assets.sh` first links the splits,
models, deployed captions and images into this folder.

Each `slurm/job_*.slurm` is the job that produced one `results/` folder (one A100 80 GB each).
Submit them from this folder (`sbatch slurm/job_caption_stage2.slurm`), or run their
`python ...` line directly with the environment variables they export.

Condition names in the code: C5 is the swap (paper C4) and C6 is evidence replay (paper C5).
Model 2 is the self check f_s and Model 3-L2 the peer check f_p (see the top-level README).

## Modules

| File | Role |
|---|---|
| `vista_account.py` | Density tiers (minimal 0-4, low 5-32, moderate 33-77, high 78-131, extreme 132+), the `DENSITY: <tier>.` account line, the tier hint given to Stage 2, tier metrics |
| `parse_scene_descriptions.py` | Description to device count (the device model; same parser that built the telemetry) |
| `clean_splits.py` | Removes rows whose telemetry tier comes from a parser error (already applied: `dataset/splits_clean/`) |
| `SmolVLM_withDataSplit.py` | **Stage 1 captioner**: LoRA fine-tuning of SmolVLM-256M (rank 16, tier-first account), CLIP score, tier accuracy of its own tier line, latency |
| `Smol_Baselines_Comparisions.py` | Caption baselines: zero-shot SmolVLM-256M, Moondream2, Qwen2.5-VL-3B |
| `density_classifier.py` | **Density estimator**: SmolVLM vision encoder (longest edge 1536) + classification head, 93.8M parameters |
| `Model2Model3BaselinesComparisions.py` | **Stage 2 library**: pair construction, cross-encoder training on reference descriptions (Model 2 / Model 3); verifier baselines (majority class, lexical cosine, tier rule, zero-shot SmolLM2-1.7B); verifier latency |
| `coobserver_experiment.py` | **Peer-check designs** (L2) and the evidence-replay donors: self check only, co-observer tier rules, co-observer account alone, joint check with and without L2 training; analytic L3 evasion |
| `caption_splits.py` | Captions every image with the deployed Stage 1 (estimated tier prefilled) |
| `caption_stage2.py` | **Deployed checks f_s and f_p**: mix training (reference descriptions + generated captions), evaluation in the reference and end-to-end settings, seeds 42-44 |
| `full_pipeline_test.py` | **End-to-end pipeline** on the test split with a chosen tier source (captioner / estimator / estimator prefilled), per-stage latency and GPU memory |
| `telemetry_baselines.py` | Baselines without vision: **B1** telemetry anomaly detection (Isolation Forest), **B2** co-observer telemetry comparison (tier gap, count gap, majority vote), McNemar tests (CPU only) |
| `download_models.py`, `preflight_check.py` | Pre-download the Hugging Face models; environment check (one short GPU job) |
| `setup/` | `setup_env.sh` (conda environment), `env_vista.sh` (sourced by every job), `requirements_vista.txt`, `link_assets.sh` |

## Run order

| # | Job | Writes | Needs | Paper |
|---|---|---|---|---|
| 0 | `job_preflight` | `PREFLIGHT_PASSED` | environment | |
| 1 | `job_stage1_tier` (`job_stage1_tier_eval`: evaluation only) | `smolvlm-uav-results-tier/`, `results_tier/` | images | captioner, CLIP score, captioner tier accuracy |
| 2 | `job_stage1_baselines_clean` | `results_baselines/` | images | caption baselines |
| 3 | `job_stage2_tier` | `saved_cross_encoder_model{2,3}_tier/`, `results_model2_model3_tier/` | splits | verifier baselines |
| 4 | `job_density_classifier` | `density_classifier/`, `results_density_classifier/` | images | density estimator |
| 5 | `job_coobserver` | `saved_cross_encoder_model3_l2/`, `results_coobserver/` | 3 | peer-check designs |
| 6 | `job_full_pipeline_tier`, `_clf`, `_clfforced` | `results_full_pipeline_tier*/` | 1, 3, 4, 5 | Stage 1 design steps (Q2), A100 latency per stage (Q4) |
| 7 | `job_caption_splits` (4-shard array) | `captions_cache/` (= `dataset/deployed_captions/`) | 1, 4 | generated accounts |
| 8 | `job_caption_stage2` | `saved_cross_encoder_model{2_mix,3_l2_mix}/`, `results_caption_stage2/` | 3, 5, 7 | f_s and f_p, both settings, mix-training ablation |
| 9 | `python telemetry_baselines.py` (CPU) | `results_telemetry_baselines/` | 5 | B1, B2 (Q1) |

The deployed checks are the `_mix` models of step 8. Steps 3 and 5 train the reference-only
models that serve as the ablation and as the starting point.

Tier source of `full_pipeline_test.py` (environment variable `VISTA_TIER_SOURCE`): `caption` = the
captioner writes its own tier line, `classifier` = the estimator's tier replaces it, `forced` = the
estimator's tier is prefilled and the captioner continues after it (deployed).
