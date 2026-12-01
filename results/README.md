# Results

Every file was written by the code in `code/` (A100) or `jetson/vista_jetson.py` (Jetson), on
the test split. JSON files hold the metrics; `*_predictions.csv` hold one row per test pair
(seed 42) and `*_raw.csv` one row per timed run. Metric keys follow the code's condition names:
`C5` = swap (paper C4), `C6` = evidence replay (paper C5), `C3_supra` = the 95 supra-resolution
fabricated forgeries; `caption` = end-to-end setting. Accuracy on a mismatch condition is its
detection rate.

| Folder | Paper | Written by |
|---|---|---|
| `results_caption_stage2/` | **f_s and f_p as deployed** (`model2_mix`, `model3_l2_mix`), both settings, seeds 42-44 (`mean_std`) and per pair (seed 42); the reference-only models `model2`, `model3_l2` on the same pairs (mix-training ablation) | `caption_stage2.py` |
| `results_telemetry_baselines/` | Q1: B1 (Isolation Forest), B2 (tier gap, count gap, majority vote; `B2_selected` tuned on validation), McNemar against VISTA, co-observer telemetry tier agreement | `telemetry_baselines.py` |
| `results_coobserver/` | Q3: peer-check designs (`designs`), co-observer tier agreement, analytic L3 evasion | `coobserver_experiment.py` |
| `results_full_pipeline_tier/` | Q2: captioner writes its own tier (L1 0.683) | `full_pipeline_test.py`, `VISTA_TIER_SOURCE=caption` |
| `results_full_pipeline_tier_clf/` | Q2: + density estimator (L1 0.765) | `VISTA_TIER_SOURCE=classifier` |
| `results_full_pipeline_tier_clfforced/` | Q2: + estimated tier prefilled (deployed Stage 1) | `VISTA_TIER_SOURCE=forced` |
| `results_a100_latency/` | Q4: A100 latency table (per stage, 50 images) and peak GPU memory | `full_pipeline_test.py`, `VISTA_TIER_SOURCE=forced` (see note) |
| `results_density_classifier/` | Q2: density estimator, tier accuracy 0.700, recall per tier, confusion | `density_classifier.py` |
| `results_tier/` | Q2: captioner, CLIP score 0.295, accuracy of its own tier line 0.576 | `SmolVLM_withDataSplit.py` |
| `results_baselines/` | Q2: caption baselines (zero-shot SmolVLM-256M, Moondream2, Qwen2.5-VL-3B) | `Smol_Baselines_Comparisions.py` |
| `results_model2_model3_tier/` | Q2: verifier baselines (majority class, lexical cosine, tier rule, zero-shot SmolLM2-1.7B) and the reference-only cross-encoders | `Model2Model3BaselinesComparisions.py` |
| `results_jetson/` | Q4: Jetson Orin Nano, see below | `jetson/vista_jetson.py` |

**Note on the A100 latency run.** The latency table comes from `results_a100_latency/`, a run of
`full_pipeline_test.py` with the estimated tier prefilled, the only full-pipeline run that records
the time of each stage (the code wrote it as `results_full_pipeline_tier_clfforced_ens/`). In that
run the density estimator was a checkpoint of another training seed (43, `classifier_variant` in
the JSON) and Stage 2 the reference-trained cross-encoders. Both have the same architecture and
input length as the deployed seed-42 models, so the cost per report is the same; the accuracy
fields of that run are not used in the paper. `code/slurm/job_full_pipeline_tier_clfforced.slurm`
measures the same per-stage latency with the released models.

## `results_jetson/`

| Folder | Table column | Main numbers (peer-corroborated) |
|---|---|---|
| `unchanged/` | Unchanged (the A100 configuration) | 7.63 s, 88 ms/token, 8.0 W, 61 J, 2.13 GB |
| `graph/` | + CUDA graph; also `accuracy_results.json` (D_j L1 0.759, L2 0.741) and `decodercheck.json` | 3.03 s, 18 ms/token, 14.4 W, 43 J, 2.18 GB |
| `edge1024_graph/` | + edge 1024 (deployed); `accuracy_results.json` (D_j L1 0.768, L2 0.750) | 2.41 s, 18 ms/token, 13.9 W, 33 J, 2.01 GB |
| `edge1024_graph_25W/` | 25 W power mode, deployed configuration | 2.65 s, 33.8 J |
| `environment.txt` | L4T version, power mode, Python packages of the board | |

`accuracy_results.json` also holds the A100 values on the same pairs (`a100_seed42`) and the
agreement between the board and the A100 (tiers, captions, decisions).
