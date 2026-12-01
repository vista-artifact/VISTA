# VISTA: artifact release

Code, data, trained models and results for the VISTA paper. VISTA checks whether the
network telemetry a UAV reports in a swarm agrees with what its camera sees. A drone that
reports "extreme density, 195 active connections" over an empty road is rejected.

```
image ─► density estimator ─► tier ──────────────┐ (prefilled as "DENSITY: <tier>.")
  │                                              ▼
  └──────────────────────────────► captioner (SmolVLM-256M + LoRA) ─► visual account
                                                                          │
telemetry sentence T_text of d_j ─────────────────────────────────────────┤
account of the co-observer d_k ───────────────────────────────────────────┤
                                                                          ▼
            Stage 2 cross-encoders:  f_s (self check)   f_p (peer check)  ─►  D_j = f_s AND f_p
```

Everything the Experimental Evaluation reports can be traced to a file in this folder. The
models and the full evaluation are reproduced on one GPU, as described below.

## Contents

| Folder | What it holds | Size |
|---|---|---|
| [`dataset/`](dataset/) | AirCopBench-Telemetry: the ns-3 scenarios and telemetry, the device model, telemetry-to-text template, fabricated telemetry, scene-level splits, deployed captions ([dataset/README.md](dataset/README.md)) | 28 MB |
| [`code/`](code/) | Training and evaluation code of every experiment, with the SLURM jobs that produced the results ([code/README.md](code/README.md)) | 0.5 MB |
| [`models/`](models/) | The four deployed models: density estimator, captioner adapter, f_s, f_p, downloaded from [Hugging Face](https://huggingface.co/Student-vista/VISTA-models) with `python models/download_models.py` ([models/README.md](models/README.md)) | 1.5 GB |
| [`results/`](results/) | Every result the paper reports, as written by the code, A100 and Jetson ([results/README.md](results/README.md)) | 35 MB |
| [`jetson/`](jetson/) | The on-board pipeline for the Jetson Orin Nano, with the CUDA-graph decoder ([jetson/README.md](jetson/README.md)) | 0.1 MB |

Not included, downloaded at first use:

- **AirCopBench images** (third-party dataset, Hugging Face `EasonFan/AirCopBench`):
  `python dataset/ImagesDescriptions/AirCopDownload.py` puts them in `AirCopBench_Data/` at the release root,
  where the CSVs expect them. Only the test images are needed to evaluate; they are listed in
  [`dataset/test_images.txt`](dataset/test_images.txt) (440 views of the 138 test scenes,
  co-observers included).
- **Base models** from Hugging Face: `HuggingFaceTB/SmolVLM-256M-Instruct` (captioner and
  density-estimator backbone), `microsoft/deberta-v3-small` (only to retrain Stage 2),
  plus the baselines (`openai/clip-vit-base-patch32` for the CLIP score, Moondream2,
  Qwen2.5-VL-3B, SmolLM2-1.7B). `python code/download_models.py` fetches them in one go.

## Condition names

The paper numbers the test conditions C1 to C5 (Table "Test conditions"). The code and
every result file keep the names used during development, where the swap is C5 and
evidence replay is C6:

| Paper | Code and result files | Account and telemetry of d_j | Label | Threat |
|---|---|---|---|---|
| C1 / E1 | C1 / E1 | own account, genuine telemetry | Match | none |
| C2 | C2 | wrong description, genuine telemetry | Mismatch | sanity |
| C3 / E3 | C3 / E3 (`C3_supra`: the 95 supra-resolution forgeries) | own account, fabricated telemetry | Mismatch | L1 fabrication |
| **C4 / E4** | **C5 / E5** | own account, donor's genuine telemetry | Mismatch | L1 replay (swap) |
| **C5 / E5** | **C6 / E6** | donor's account and telemetry | Mismatch | L2 replay |

C = reference setting (Stage 2 receives the reference description), E = end-to-end setting
(Stage 2 receives the account generated from the image). In result files the end-to-end
test set is named `caption`. In the code, Model 2 is f_s and Model 3-L2 is f_p; the
deployed versions are `model2_mix` and `model3_l2_mix` (mix training).

## Check the dataset (CPU, minutes)

```bash
pip install numpy pandas
python dataset/reproduce_dataset.py  # rebuilds the dataset files from the ns-3 outputs and checks them
```

## Where each result of the paper comes from

Checks are the mean over seeds 42, 43, 44 (`mean_std` in the JSON files); per-pair results use
seed 42 (`*_predictions.csv`).

| Paper | Result | Source |
|---|---|---|
| Setup, dataset | splits of 1430 / 316 / 373 images, 344 Stage-2 test images (122 Real-2, 186 Sim-3, 36 Sim-5), 95 supra-resolution forgeries (80 raise, 15 lower the tier) | `dataset/splits_clean/`, `dataset/SceneSplit/` |
| Setup, co-observers | honest tiers equal in 37%, within one tier in 89% | `results/results_coobserver/coobserver_results.json` (`coobserver_tier_agreement_honest`) |
| Q1, Fig. `fig_l1_tradeoff` | B1, B2 against f_s and f_p | `results/results_telemetry_baselines/`, `results/results_caption_stage2/` |
| Q1 | B1 detects no fabricated forgery, ROC AUC at chance; telemetry tiers of co-observers equal in 39% | `results/results_telemetry_baselines/telemetry_baselines_results.json` |
| Q1 | f_s L1 accuracy 0.975 (reference), 0.780 (end to end); swaps 98.3% / 84.7%; best baseline 0.654 | `results/results_caption_stage2/caption_stage2_results.json` (`model2_mix`); `telemetry_baselines_results.json` (`B2_count`) |
| Q1, McNemar | deployed f_s vs B2 count gap, end to end (seed 42): 200 vs 106 discordant pairs, p = 8.4e-8 (B1: p = 3.7e-34); reference-trained f_s vs B2 count gap, reference: p = 2.3e-42 | `telemetry_baselines_results.json` (`mcnemar_vs_vista`); the deployed comparison from the seed-42 predictions in `results/results_caption_stage2/` and `results/results_telemetry_baselines/` |
| Q2, Stage-1 design steps | captioner's own tier 0.683, + density estimator 0.765, + prefilled tier, + mix training 0.780 | `results/results_full_pipeline_tier/`, `_tier_clf/`, `_tier_clfforced/`, `results/results_caption_stage2/` |
| Q2, tier accuracy | estimator 0.700 (97.3% within one tier) vs captioner 0.576; extreme recall 0.07 to 0.63 | `results/results_density_classifier/`, `results/results_tier/model1_results.json` |
| Q2, Fig. `fig_tier_error` | honest acceptance by tier error | `results/results_caption_stage2/caption_stage2_test_predictions.csv`, `dataset/deployed_captions/` |
| Q2, CLIP score | 0.295 vs 0.267 / 0.281 / 0.283 | `results/results_tier/model1_results.json`, `results/results_baselines/baseline_comparison_results.json` |
| Q2, verifier baselines | majority class, lexical cosine, tier rule, zero-shot SmolLM2-1.7B | `results/results_model2_model3_tier/model2_model3_results.json` |
| Q2, decision rule | D_j: 64.8% honest acceptance, L1 0.769, L2 detection 75.0% (end to end) | `results/results_caption_stage2/caption_stage2_test_predictions.csv` (seed 42; D_j = f_s AND f_p) |
| Q3, Fig. `fig_roc_l2` | ROC AUC 0.56 (f_s), 0.90 / 0.81 (f_p); f_p detects 73.2% / 73.5% | `results/results_caption_stage2/` |
| Q3, Fig. `fig_peer_designs` | peer-check designs; joint check without L2 training detects 4.4% | `results/results_coobserver/coobserver_results.json` (`designs`) |
| Q3, Fig. `fig_collusion` | evasion over r intervals with 3 co-observers: 3.4% for VISTA, 87.2% for a self check (r = 5, one colluder) | analytic, from the L2 detection rates above |
| Q4, Table "Latency per report on the A100" | 0.21 s / 1.84 s / 9 ms; 2.06 s and 2.03 s; 1.33 GB | `results/results_a100_latency/full_pipeline_results.json` (see the note in [results/README.md](results/README.md)) |
| Q4, Table "Cost and accuracy on the Jetson" | Unchanged / + CUDA graph / + edge 1024, and the 25 W check | `results/results_jetson/` |
| Ablations | reference-only training: f_p accepts 42.7% of honest drones end to end; f_s 0.613 to 0.693, L1 0.762 to 0.780 | `results/results_caption_stage2/` (`model2`, `model3_l2` = reference-only; `*_mix` = deployed) |

## Reproduce the models and the evaluation (one GPU)

Training and evaluation ran on one NVIDIA A100 80 GB per job, in bf16. Every `results/` folder
was written by one job in [`code/slurm/`](code/slurm/), listed in run order in
[code/README.md](code/README.md).

1. **Environment** (Python 3.11, CUDA 12.6):
   ```bash
   pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
   pip install -r code/setup/requirements_vista.txt
   python code/download_models.py      # base models, so the jobs can run offline
   ```
   (`code/setup/setup_env.sh` builds the same environment with conda; the SLURM jobs source
   `code/setup/env_vista.sh`.)
2. **Images**: `python dataset/ImagesDescriptions/AirCopDownload.py` (into `AirCopBench_Data/` at
   the release root).
3. **Link** the splits, models, captions and images into `code/`: `bash code/setup/link_assets.sh`.
4. **Evaluate the released models** end to end on the test split, without retraining (any CUDA GPU):
   `python jetson/vista_jetson.py accuracy` captions every test image with the released Stage 1 and
   scores f_s, f_p and D_j next to the A100 values (`jetson/results_jetson/accuracy_results.json`).
5. **Retrain and re-run** any experiment from `code/` with the job that produced it, in the run order
   of [code/README.md](code/README.md), e.g. `sbatch slurm/job_caption_stage2.slurm` (trains and scores
   f_s and f_p). Without SLURM, run the `python ...` line of the job with the variables it exports.

On the Jetson Orin Nano, see [jetson/README.md](jetson/README.md).

## Licenses

The images and reference descriptions derive from AirCopBench and follow its terms. The base
models follow their Hugging Face licenses.
