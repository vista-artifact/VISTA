"""
SmolVLM_withDataSplit.py

Stage 1 captioner of VISTA: LoRA fine-tuning of SmolVLM-256M-Instruct (rank 16, bf16) on the
scene-level split, and its evaluation on the test split.

Every training target starts with the account line "DENSITY: <tier>." (vista_account.py), the
density tier of the reference description, followed by the description itself, so the captioner
states the tier before the free text (tier-first account).

Evaluation (base bf16 + adapter, the deployed configuration):
    CLIP score of the description (account line removed), accuracy of the captioner's own tier
    line, latency over 50 test images, adapter size.

Output
    smolvlm-uav-results-tier/adapter_final/    LoRA adapter
    results_tier/
        model1_results.json        metrics (key C_adapter_bf16)
        model1_C_per_image.csv     every test caption and its CLIP score
        model1_qos_raw.csv         per-image latency
        model1_loss_history.json, model1_param_counts.json, *.png

Usage:  python SmolVLM_withDataSplit.py                     # train, then evaluate
        VISTA_EVAL_ONLY=1 python SmolVLM_withDataSplit.py   # evaluate the existing adapter
"""
import os
import gc
import json
import time
import logging
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    Idefics3ForConditionalGeneration,
    TrainingArguments,
    Trainer,
    CLIPProcessor,
    CLIPModel,
)
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import Dataset

import vista_account as va

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("Model1Eval")

ACCOUNT = "tier"   # account line "DENSITY: <tier>." (vista_account.py)
RESULTS_DIR = "./results_tier"
os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------------------------------
class Config:
    MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
    CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
    OUTPUT_DIR = "./smolvlm-uav-results-tier"
    SEED = 42
    BATCH_SIZE = 4
    GRADIENT_ACCUMULATION = 4
    LEARNING_RATE = 1e-4
    EPOCHS = 3
    LORA_R = 16
    LORA_ALPHA = 32
    ATTN_IMPLEMENTATION = "sdpa"
    PROMPT = "Describe this image accurately for an edge-vision system."
    MAX_NEW_TOKENS = 72   # the tier line (~6 tokens) and 64 tokens of free text
    QOS_N_WARMUP = 5
    QOS_N_TRIALS = 50  # each trial uses a distinct, randomly sampled test image


# --------------------------------------------------------------------------
# 1b. ACCOUNT LINE
# --------------------------------------------------------------------------
def training_target(description: str, group: str) -> str:
    """Tier line of the reference description, then the description."""
    return f"{va.account_line(description, group)}\n{description}"


split_account = va.split_account   # (tier or None, text without the account line)


# --------------------------------------------------------------------------
# 2. DATA COLLATOR (training)
# --------------------------------------------------------------------------
@dataclass
class SmolVLMServiceCollator:
    processor: AutoProcessor

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts, images = [], []
        for example in examples:
            messages = [
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": Config.PROMPT},
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": training_target(example["description_correct"], example["group"])}]},
            ]
            texts.append(self.processor.apply_chat_template(messages, add_generation_prompt=False))
            try:
                img = Image.open(example["image_path"]).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224), color=0)
            images.append([img])

        self.processor.tokenizer.padding_side = "right"
        batch = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()

        for i, example in enumerate(examples):
            prompt_messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": Config.PROMPT}
            ]}]
            prompt_text = self.processor.apply_chat_template(prompt_messages, add_generation_prompt=True)
            prompt_inputs = self.processor(text=[prompt_text], images=[images[i]], return_tensors="pt")
            prompt_len = prompt_inputs["input_ids"].shape[1]
            labels[i, :prompt_len] = -100

        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch



# --------------------------------------------------------------------------
# 3. QUALITY EVALUATOR — full test set, CLIPScore only
# --------------------------------------------------------------------------
class QualityEvaluator:
    def __init__(self, device):
        self.device = device
        self.clip_model = CLIPModel.from_pretrained(Config.CLIP_MODEL_ID).to(device)
        self.clip_processor = CLIPProcessor.from_pretrained(Config.CLIP_MODEL_ID)

    @torch.no_grad()
    def generate(self, model, processor, image_path: str) -> Optional[str]:
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            return None
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": Config.PROMPT}
        ]}]
        prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt_text, images=[[image]], return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(**inputs, max_new_tokens=Config.MAX_NEW_TOKENS)
        response_tokens = generated_ids[0][prompt_len:]
        return processor.decode(response_tokens, skip_special_tokens=True).strip()

    def compute_metrics(self, model, processor, eval_dataset) -> Dict[str, Any]:
        model.eval()
        clip_scores = []
        n_generated = 0
        account_rows = []
        per_image = []

        logger.info(f"Generating responses for all {len(eval_dataset)} test samples...")
        for i in tqdm(range(len(eval_dataset))):
            example = eval_dataset[i]
            response = self.generate(model, processor, example["image_path"])
            if response is None:
                continue
            n_generated += 1
            raw_response = response
            # CLIP scores the description only (account line removed)
            account, response = split_account(response)
            reference = va.description_tier(example["description_correct"], example["group"])
            account_rows.append((account, reference, example["group"]))
            per_image.append({"image_path": example["image_path"], "group": example["group"],
                              "caption": raw_response, "clip_score": np.nan})

            try:
                image = Image.open(example["image_path"]).convert("RGB")
                # Truncate to CLIP's 77-token limit rather than failing (and
                # silently skipping) on long captions.
                clip_in = self.clip_processor(text=[response], images=image, return_tensors="pt", padding=True,
                                              truncation=True, max_length=77).to(self.device)
                clip_out = self.clip_model(**clip_in)
                img_emb = clip_out.image_embeds / clip_out.image_embeds.norm(dim=-1, keepdim=True)
                txt_emb = clip_out.text_embeds / clip_out.text_embeds.norm(dim=-1, keepdim=True)
                clip_scores.append(torch.matmul(img_emb, txt_emb.T).item())
                per_image[-1]["clip_score"] = clip_scores[-1]
            except Exception:
                pass

        metrics = {
            "clip_score_mean": float(np.mean(clip_scores)),
            "clip_score_std": float(np.std(clip_scores)),
            "n_samples": n_generated,
        }
        metrics.update(va.tier_metrics(account_rows))
        self.last_per_image = pd.DataFrame(per_image)  # per-image captions and CLIP scores (paired tests)
        return metrics


# --------------------------------------------------------------------------
# 4. QoS PROFILER — proper warmup, synchronization, full-test-set sampling
# --------------------------------------------------------------------------
class QoSProfiler:
    @staticmethod
    def benchmark(model, processor, image_paths: List[str], run_name: str) -> Dict[str, Any]:
        device = "cuda"
        model.eval()

        # image_paths is expected to already be a random sample of length
        # QOS_N_TRIALS spanning the entire test set (see sample_qos_image_paths).
        images = image_paths

        prepared = []
        for p in images:
            image = Image.open(p).convert("RGB")
            msg = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": Config.PROMPT}
            ]}]
            prompt = processor.apply_chat_template(msg, add_generation_prompt=True)
            inputs = processor(text=prompt, images=[[image]], return_tensors="pt").to(device)
            prepared.append(inputs)

        # warmup
        for i in range(Config.QOS_N_WARMUP):
            with torch.no_grad():
                _ = model.generate(**prepared[i % len(prepared)], max_new_tokens=Config.MAX_NEW_TOKENS)

        torch.cuda.reset_peak_memory_stats()
        latencies, throughputs = [], []

        for inputs in prepared:
            prompt_len = inputs["input_ids"].shape[1]
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=Config.MAX_NEW_TOKENS)
            torch.cuda.synchronize()
            end = time.perf_counter()

            latency = end - start
            new_tokens = len(output[0]) - prompt_len
            latencies.append(latency)
            throughputs.append(new_tokens / latency)

        latencies_ms = np.array(latencies) * 1000
        result = {
            "run": run_name,
            "mean_latency_ms": float(np.mean(latencies_ms)),
            "p50_latency_ms": float(np.percentile(latencies_ms, 50)),
            "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
            "p99_latency_ms": float(np.percentile(latencies_ms, 99)),
            "mean_throughput_tps": float(np.mean(throughputs)),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
        }

        pd.DataFrame({"run": run_name, "latency_ms": latencies_ms}).to_csv(
            f"{RESULTS_DIR}/model1_qos_raw.csv",
            mode="a",
            header=not os.path.exists(f"{RESULTS_DIR}/model1_qos_raw.csv"),
            index=False,
        )
        return result


# --------------------------------------------------------------------------
# 5. UTILITIES
# --------------------------------------------------------------------------
def sample_qos_image_paths(df: pd.DataFrame, n: int, seed: int = 42) -> List[str]:
    """Randomly sample n image paths from the ENTIRE test set (with
    replacement only if the test set is smaller than n), so QoS latency
    is measured across the full content diversity of the test split
    rather than a small fixed subset."""
    rng = np.random.default_rng(seed)
    paths = df["image_path"].tolist()
    replace = len(paths) < n
    idx = rng.choice(len(paths), size=n, replace=replace)
    return [paths[i] for i in idx]


def count_parameters(model) -> Dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total, "trainable_pct": 100 * trainable / total}


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 ** 2)


def load_base(precision: str = "bf16"):
    """bf16 base model and processor (the captioner is trained and deployed in bf16)."""
    assert precision == "bf16", precision
    processor = AutoProcessor.from_pretrained(Config.MODEL_ID)
    model = Idefics3ForConditionalGeneration.from_pretrained(
        Config.MODEL_ID, dtype=torch.bfloat16, device_map="auto",
        _attn_implementation=Config.ATTN_IMPLEMENTATION,
    )
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    return model, processor


def attach_adapter(model, adapter_path: str):
    return PeftModel.from_pretrained(model, adapter_path)


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# 6. TRAINING (LoRA adapter on the bf16 base it is deployed on)
# --------------------------------------------------------------------------
def train_adapter(train_ds, val_ds) -> str:
    model, processor = load_base("bf16")
    model = get_peft_model(model, LoraConfig(
        r=Config.LORA_R, lora_alpha=Config.LORA_ALPHA,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        task_type="CAUSAL_LM", lora_dropout=0.05,
    ))
    param_counts = count_parameters(model)
    logger.info(f"LoRA parameter counts: {param_counts}")

    train_args = TrainingArguments(
        output_dir=Config.OUTPUT_DIR,
        per_device_train_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=Config.GRADIENT_ACCUMULATION,
        learning_rate=Config.LEARNING_RATE,
        num_train_epochs=Config.EPOCHS,
        bf16=True,
        logging_steps=5,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=50,
        report_to="none",
        remove_unused_columns=False,
        save_strategy="no",
        seed=Config.SEED,
    )
    trainer = Trainer(
        model=model, args=train_args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=SmolVLMServiceCollator(processor),
    )
    logger.info("Starting LoRA fine-tuning...")
    trainer.train()

    adapter_path = f"{Config.OUTPUT_DIR}/adapter_final"
    model.save_pretrained(adapter_path)

    # export loss curve
    log_history = trainer.state.log_history
    with open(f"{RESULTS_DIR}/model1_loss_history.json", "w") as f:
        json.dump(log_history, f, indent=2)

    with open(f"{RESULTS_DIR}/model1_param_counts.json", "w") as f:
        json.dump(param_counts, f, indent=2)

    free(model)
    return adapter_path


# --------------------------------------------------------------------------
# 7. MAIN: train, then evaluate base bf16 + adapter (key C_adapter_bf16)
# --------------------------------------------------------------------------
def main():
    def load_csv(path):
        if not os.path.exists(path):
            logger.error(f"{path} not found.")
            return None
        df = pd.read_csv(path)
        df["image_path"] = df["image_path"].str.replace("\\", "/", regex=False)
        return df

    train_df = load_csv("AirCop_Text_Telemetry_train.csv")
    val_df = load_csv("AirCop_Text_Telemetry_val.csv")
    test_df = load_csv("AirCop_Text_Telemetry_test.csv")
    if train_df is None or test_df is None:
        raise FileNotFoundError("Train/test CSVs missing. Split the data first.")

    train_ds = Dataset.from_pandas(train_df)
    val_ds = Dataset.from_pandas(val_df) if val_df is not None else None
    test_ds = Dataset.from_pandas(test_df)

    qos_image_paths = sample_qos_image_paths(test_df, n=Config.QOS_N_TRIALS, seed=Config.SEED)
    quality_eval = QualityEvaluator(device="cuda")

    all_results = {"account": ACCOUNT, "max_new_tokens": Config.MAX_NEW_TOKENS,
                   "train_precision": "bf16", "n_train": len(train_df), "n_test": len(test_df),
                   "epochs": Config.EPOCHS}

    # ---- Train adapter (once); VISTA_EVAL_ONLY=1 reuses an adapter already trained ----
    adapter_path = f"{Config.OUTPUT_DIR}/adapter_final"
    if os.environ.get("VISTA_EVAL_ONLY") == "1":
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(f"VISTA_EVAL_ONLY=1 but no adapter at {adapter_path}")
        logger.info(f"Evaluation only: reusing {adapter_path}")
        all_results["eval_only"] = True
    else:
        adapter_path = train_adapter(train_ds, val_ds)

    # ---- Evaluation: base bf16 + adapter ----
    logger.info("=== Evaluation: base bf16 + LoRA adapter ===")
    model, processor = load_base("bf16")
    model = attach_adapter(model, adapter_path)
    all_results["C_adapter_bf16"] = {
        **quality_eval.compute_metrics(model, processor, test_ds),
        **QoSProfiler.benchmark(model, processor, qos_image_paths, "C_adapter_bf16"),
    }
    quality_eval.last_per_image.to_csv(f"{RESULTS_DIR}/model1_C_per_image.csv", index=False)
    free(model)

    # ---- disk sizes ----
    disk_sizes = {"adapter_only_mb": dir_size_mb(adapter_path)}
    all_results["disk_sizes_mb"] = disk_sizes

    with open(f"{RESULTS_DIR}/model1_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"All results written to {RESULTS_DIR}/model1_results.json")

    make_plots(all_results)


# --------------------------------------------------------------------------
# 8. FIGURES
# --------------------------------------------------------------------------
def make_plots(all_results: Dict[str, Any]):
    run_names = ["C_adapter_bf16"]
    colors = {"C_adapter_bf16": "#ff7f0e"}

    # --- Latency CDF ---
    qos_raw = pd.read_csv(f"{RESULTS_DIR}/model1_qos_raw.csv")
    plt.figure(figsize=(7, 5))
    for run in run_names:
        lats = np.sort(qos_raw[qos_raw["run"] == run]["latency_ms"].values)
        cdf = np.arange(1, len(lats) + 1) / len(lats)
        plt.plot(lats, cdf * 100, label=run, color=colors[run], linewidth=2)
    plt.xlabel("Inference Latency (ms)")
    plt.ylabel("Cumulative Probability (%)")
    plt.title("Empirical CDF of Model 1 Inference Latency")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model1_latency_cdf.png", dpi=300)
    plt.close()

    # --- Training loss curve ---
    with open(f"{RESULTS_DIR}/model1_loss_history.json") as f:
        log_history = json.load(f)
    steps = [e["step"] for e in log_history if "loss" in e]
    losses = [e["loss"] for e in log_history if "loss" in e]
    plt.figure(figsize=(7, 5))
    plt.plot(steps, losses, color="#d62728", linewidth=1.5)
    plt.xlabel("Training Step")
    plt.ylabel("Training Loss")
    plt.title("Model 1 LoRA Fine-Tuning Loss")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model1_loss_curve.png", dpi=300)
    plt.close()

    # --- Trade-off scatter: latency vs quality ---
    plt.figure(figsize=(7, 5))
    for run in run_names:
        r = all_results[run]
        plt.scatter(r["mean_latency_ms"], r["clip_score_mean"], s=90, color=colors[run], label=run)
        plt.annotate(run, (r["mean_latency_ms"], r["clip_score_mean"]),
                     textcoords="offset points", xytext=(6, 6), fontsize=8)
    plt.xlabel("Mean Inference Latency (ms)")
    plt.ylabel("Mean CLIPScore")
    plt.title("Model 1: Quality vs. Latency Trade-off")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model1_tradeoff.png", dpi=300)
    plt.close()

    logger.info(f"Figures written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()