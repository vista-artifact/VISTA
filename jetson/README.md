# VISTA on a Jetson Orin Nano

`vista_jetson.py` runs the deployed pipeline on the board: density estimator, captioner with the
tier prefilled, and the checks f_s and f_p. It uses the same models, prompt, greedy decoding and
test pairs as the A100 evaluation, and imports only the light modules of `code/`, so the board
needs no training dependencies.

Measured on an NVIDIA Jetson Orin Nano Developer Kit Super (8 GB shared memory), L4T R36.4.4,
MAXN SUPER power mode, Python 3.10, PyTorch 2.8.0 (JetPack wheel), transformers 4.57.1, peft 0.17.1.
The full package list is in `results/results_jetson/environment.txt`.

## Setup

1. Copy the release folder to the board, with the test images in `AirCopBench_Data/` at its root.
   Only the images listed in `dataset/test_images.txt` are needed (440 views of the 138 test
   scenes, co-observers included; paths as in the CSVs).
2. Install the JetPack PyTorch wheel for your L4T version, then the remaining packages
   (`transformers==4.57.1 peft==0.17.1 accelerate pandas pillow scikit-learn sentencepiece`).
   Do not install the x86 `torch` from pip.
3. The base model `HuggingFaceTB/SmolVLM-256M-Instruct` is downloaded at the first run.

## Runs of the paper (Table "Cost and accuracy on the Jetson Orin Nano")

```bash
# column "Unchanged": the A100 configuration as is                 -> jetson/results_jetson/
python jetson/vista_jetson.py latency
# column "+ CUDA graph"                                             -> jetson/results_jetson/graph/
python jetson/vista_jetson.py latency  --graph
python jetson/vista_jetson.py accuracy --graph
# column "+ edge 1024" (deployed configuration)                     -> jetson/results_jetson/edge1024_graph/
python jetson/vista_jetson.py latency  --graph --cap-edge 1024
python jetson/vista_jetson.py accuracy --graph --cap-edge 1024
# decoder check: CUDA-graph decoder against transformers' generate, same inputs
python jetson/vista_jetson.py decodercheck --graph
```

The 25 W check is the deployed `latency` run after switching the power mode
(`sudo nvpmodel -m <25 W mode>`); the folder name does not record the power mode, so that run
was renamed `edge1024_graph_25W/`. The released outputs of all these runs are in
[`results/results_jetson/`](../results/results_jetson/).

| Mode | Measures | Output |
|---|---|---|
| `latency` | 10 s idle baseline, 5 warm-up and 50 timed reports. Per stage: estimator, captioner (prefill, decoding, ms per token), f_s, f_p; self-only and peer-corroborated totals (mean, p50, p95). GPU memory per model and peak. Board power (VDD_IN), RAM and temperature from tegrastats. Energy per report = mean power x mean latency. | `latency_results.json`, `latency_raw.csv`, `tegrastats_latency.csv` |
| `accuracy` | Captions every test image and co-observer on the board, then scores E1, E3, E5, E6 (paper E1, E3, E4, E5) with f_s, f_p and D_j, next to the A100 values. Agreement with the A100: tier, caption, decisions. Resumable from `captions_jetson.csv`. | `accuracy_results.json`, `captions_jetson.csv`, `predictions_jetson.csv`, `tegrastats_accuracy.csv` |
| `decodercheck` | Captions images twice, with `generate` and with the CUDA-graph decoder, and compares both with the A100 captions. | `decodercheck.json`, `decodercheck.csv` |

## The CUDA-graph decoder (`--graph`)

Unchanged, decoding takes 88 ms per token and the GPU is busy only 44% of the time: the CPU
launches many small kernels for every token. With `--graph`, the prompt is prefilled by the
unchanged model, its key-value cache is copied into fixed buffers, and one decoding step is
recorded once as a CUDA graph and replayed for every token. Weights and the greedy decoding
rule are unchanged; decoding drops to 18 ms per token. `--cap-edge 1024` resizes the captioner
input to a longest edge of 1024 pixels.

Other options: `--verifier-dtype bfloat16` (default float32, as on the A100), `--cap-tokens`,
`--fp16`, `--n`, `--warmup`.
