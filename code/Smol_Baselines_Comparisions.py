import os
import gc
import json
import time
import logging
from typing import Dict, List, Any, Optional

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    AutoModelForCausalLM,
    Idefics3ForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    CLIPProcessor,
    CLIPModel,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("BaselineComparison")

# VISTA_BASELINE_RESULTS_DIR: output folder (baseline_qos_raw.csv is appended to, so use a fresh one per run)
RESULTS_DIR = os.environ.get("VISTA_BASELINE_RESULTS_DIR", "./results_baselines")
os.makedirs(RESULTS_DIR, exist_ok=True)


class Config:
    CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
    PROMPT = "Describe this image accurately for an edge-vision system."
    MAX_NEW_TOKENS = 64
    QOS_N_WARMUP = 5
    QOS_N_TRIALS = 50
    QOS_N_IMAGES = 10
    DEVICE = "cuda"


# --------------------------------------------------------------------------
# Adapters — one per model family, each exposes load() and caption(image)
# --------------------------------------------------------------------------
class SmolVLMBaseline:
    name = "SmolVLM-256M-Instruct (zero-shot)"
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"

    def load(self):
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Idefics3ForConditionalGeneration.from_pretrained(
            self.model_id, dtype=torch.bfloat16, device_map="auto",
            _attn_implementation="sdpa",
        )
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
        self.model.config.pad_token_id = self.processor.tokenizer.pad_token_id
        return self

    @torch.no_grad()
    def caption(self, image: Image.Image) -> str:
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": Config.PROMPT}
        ]}]
        prompt_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt_text, images=[[image]], return_tensors="pt").to(Config.DEVICE)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = self.model.generate(**inputs, max_new_tokens=Config.MAX_NEW_TOKENS)
        response_tokens = generated_ids[0][prompt_len:]
        return self.processor.decode(response_tokens, skip_special_tokens=True).strip()

    def free(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class MoondreamBaseline:
    name = "Moondream2"
    model_id = "vikhyatk/moondream2"
    revision = "2025-06-21"  # pin explicitly for reproducibility

    def load(self):
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            revision=self.revision,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map={"": Config.DEVICE},
        )
        return self

    @torch.no_grad()
    def caption(self, image: Image.Image) -> str:
        # Moondream's captioning skill uses a fixed length setting rather than
        # a free-text prompt; "normal" is the closest analogue to the
        # single-sentence descriptive prompt used for the other two models.
        result = self.model.caption(image, length="normal")
        return result["caption"].strip()

    def free(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class Qwen25VLBaseline:
    name = "Qwen2.5-VL-3B-Instruct"
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

    def load(self):
        from qwen_vl_utils import process_vision_info
        self._process_vision_info = process_vision_info
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, dtype=torch.bfloat16, device_map="auto",
            attn_implementation="sdpa",
        )
        return self

    @torch.no_grad()
    def caption(self, image: Image.Image) -> str:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": Config.PROMPT},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = self._process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(Config.DEVICE)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = self.model.generate(**inputs, max_new_tokens=Config.MAX_NEW_TOKENS)
        response_tokens = generated_ids[0][prompt_len:]
        return self.processor.decode(response_tokens, skip_special_tokens=True).strip()

    def free(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Shared quality + QoS evaluation, model-agnostic
# --------------------------------------------------------------------------
CLIP_MAX_TOKENS = 77  # CLIP text encoder context length


class ClipScorer:
    def __init__(self, device):
        self.device = device
        self.model = CLIPModel.from_pretrained(Config.CLIP_MODEL_ID).to(device)
        self.processor = CLIPProcessor.from_pretrained(Config.CLIP_MODEL_ID)

    def is_truncated(self, text: str) -> bool:
        """True if CLIP only sees the first 77 tokens of this caption."""
        return len(self.processor.tokenizer(text)["input_ids"]) > CLIP_MAX_TOKENS

    def score(self, image: Image.Image, text: str) -> Optional[float]:
        # Captions longer than CLIP's 77-token limit are truncated, not
        # skipped (most Moondream2 captions exceed 77 tokens).
        try:
            inputs = self.processor(text=[text], images=image, return_tensors="pt", padding=True,
                                    truncation=True, max_length=CLIP_MAX_TOKENS).to(self.device)
            out = self.model(**inputs)
            img_emb = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            txt_emb = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
            return torch.matmul(img_emb, txt_emb.T).item()
        except Exception:
            return None


def evaluate_quality(adapter, test_df: pd.DataFrame, clip_scorer: ClipScorer) -> Dict[str, Any]:
    clip_scores = []
    per_image = []
    n_ok = n_truncated = 0
    logger.info(f"[{adapter.name}] generating captions for {len(test_df)} test samples...")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        try:
            image = Image.open(row["image_path"]).convert("RGB")
        except Exception:
            continue
        caption = adapter.caption(image)
        s = clip_scorer.score(image, caption)
        per_image.append({"image_path": row["image_path"], "caption": caption, "clip_score": s})
        if s is not None:
            clip_scores.append(s)
            n_ok += 1
            n_truncated += clip_scorer.is_truncated(caption)
    if n_ok < len(test_df):
        logger.warning(f"[{adapter.name}] only {n_ok}/{len(test_df)} captions could be scored")
    # per-image captions and CLIP scores, for paired tests against SmolVLM + LoRA
    safe_name = "".join(c if c.isalnum() else "_" for c in adapter.name)
    pd.DataFrame(per_image).to_csv(f"{RESULTS_DIR}/baseline_{safe_name}_per_image.csv", index=False)
    return {
        "clip_score_mean": float(np.mean(clip_scores)),
        "clip_score_std": float(np.std(clip_scores)),
        "n_samples": n_ok,
        "n_truncated_to_77_tokens": int(n_truncated),
    }


def benchmark_qos(adapter, image_paths: List[str]) -> Dict[str, Any]:
    images = [Image.open(p).convert("RGB") for p in
              (image_paths * ((Config.QOS_N_TRIALS // len(image_paths)) + 1))[:Config.QOS_N_TRIALS]]

    for i in range(Config.QOS_N_WARMUP):
        _ = adapter.caption(images[i % len(images)])

    torch.cuda.reset_peak_memory_stats()
    latencies = []
    for image in images:
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = adapter.caption(image)
        torch.cuda.synchronize()
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

    lats = np.array(latencies)
    result = {
        "mean_latency_ms": float(np.mean(lats)),
        "p50_latency_ms": float(np.percentile(lats, 50)),
        "p95_latency_ms": float(np.percentile(lats, 95)),
        "p99_latency_ms": float(np.percentile(lats, 99)),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
    }
    pd.DataFrame({"model": adapter.name, "latency_ms": lats}).to_csv(
        f"{RESULTS_DIR}/baseline_qos_raw.csv",
        mode="a", header=not os.path.exists(f"{RESULTS_DIR}/baseline_qos_raw.csv"), index=False,
    )
    return result


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    """Default: evaluate all three baselines and write fresh results.

    --only NAME (repeatable, e.g. --only Moondream2): evaluate only those
    baselines and MERGE them into the existing results/ files: their entry
    in baseline_comparison_results.json and their rows in
    baseline_qos_raw.csv are replaced, every other model is kept as is.
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", action="append", default=None,
                        help="baseline name to (re)run and merge into existing results")
    args = parser.parse_args()

    test_df = pd.read_csv("AirCop_Text_Telemetry_test.csv")
    test_df["image_path"] = test_df["image_path"].str.replace("\\", "/", regex=False)
    qos_image_paths = test_df["image_path"].tolist()[: Config.QOS_N_IMAGES]

    baselines = [SmolVLMBaseline(), MoondreamBaseline(), Qwen25VLBaseline()]
    all_results = {}
    if args.only:
        unknown = set(args.only) - {b.name for b in baselines}
        if unknown:
            raise SystemExit(f"Unknown baseline(s) {unknown}; choose from {[b.name for b in baselines]}")
        baselines = [b for b in baselines if b.name in args.only]
        results_path = f"{RESULTS_DIR}/baseline_comparison_results.json"
        qos_path = f"{RESULTS_DIR}/baseline_qos_raw.csv"
        if not (os.path.exists(results_path) and os.path.exists(qos_path)):
            raise SystemExit(f"--only merges into {results_path} and {qos_path}; copy them there first")
        with open(results_path) as f:
            all_results = json.load(f)
        qos_raw = pd.read_csv(qos_path)
        qos_raw[~qos_raw["model"].isin(args.only)].to_csv(qos_path, index=False)
        logger.info(f"Re-running {args.only}; keeping {[k for k in all_results if k not in args.only]}")

    clip_scorer = ClipScorer(device=Config.DEVICE)
    for adapter in baselines:
        logger.info(f"=== Loading {adapter.name} ===")
        adapter.load()

        params = count_params(adapter.model) if hasattr(adapter, "model") else None
        quality = evaluate_quality(adapter, test_df, clip_scorer)
        qos = benchmark_qos(adapter, qos_image_paths)

        all_results[adapter.name] = {"total_params": params, **quality, **qos}
        if args.only:
            all_results[adapter.name]["note"] = "re-run separately with --only and merged"
        adapter.free()

    with open(f"{RESULTS_DIR}/baseline_comparison_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results written to {RESULTS_DIR}/baseline_comparison_results.json")

    make_plots(all_results)


def make_plots(all_results: Dict[str, Any]):
    colors = {
        "SmolVLM-256M-Instruct (zero-shot)": "#7f7f7f",
        "Moondream2": "#1f77b4",
        "Qwen2.5-VL-3B-Instruct": "#d62728",
    }

    qos_raw = pd.read_csv(f"{RESULTS_DIR}/baseline_qos_raw.csv")
    plt.figure(figsize=(7, 5))
    for name in all_results:
        lats = np.sort(qos_raw[qos_raw["model"] == name]["latency_ms"].values)
        cdf = np.arange(1, len(lats) + 1) / len(lats)
        plt.plot(lats, cdf * 100, label=name, color=colors.get(name), linewidth=2)
    plt.xlabel("End-to-End Inference Latency (ms)")
    plt.ylabel("Cumulative Probability (%)")
    plt.title("Baseline Comparison: End-to-End Latency CDF")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/baseline_latency_cdf.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    for name, r in all_results.items():
        plt.scatter(r["mean_latency_ms"], r["clip_score_mean"], s=90, color=colors.get(name), label=name)
        plt.annotate(name, (r["mean_latency_ms"], r["clip_score_mean"]),
                     textcoords="offset points", xytext=(6, 6), fontsize=8)
    plt.xlabel("Mean End-to-End Latency (ms)")
    plt.ylabel("Mean CLIPScore")
    plt.title("Baseline Comparison: Quality vs. Latency")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/baseline_tradeoff.png", dpi=300)
    plt.close()

    logger.info(f"Figures written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()