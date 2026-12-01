"""
density_classifier.py

Density-tier estimator of the VISTA verification module: SmolVLM-256M's own
vision encoder and connector with a small head (93.8M parameters in all) that
classifies the scene directly into one of the five telemetry density tiers
(vista_account.TIER_NAMES).

Why: the tier-first captioner states the tier in ~6 tokens of a ~200-token
target, so the tier gets a small share of its training signal. Here the
whole loss is on the tier.

Model
    image -> Idefics3 image processor (longest edge 1536: a 1920x1080 frame
             becomes 6 tiles of 512 + 1 global view, so small vehicles stay
             visible) -> vision encoder + connector -> per tile, mean over
             its 64 tokens -> mean and max over tiles (1152) + subset
             embedding (the device model differs per subset) -> MLP -> 5 tiers
Training
    labels: tier of the reference description's expected device count
    (the tier the genuine telemetry reports, vista_account.description_tier);
    soft ordinal targets (a one-tier miss costs less than a three-tier one),
    class weights 1/sqrt(frequency); fp32 weights with bf16 autocast (bf16
    weights would round away the small encoder updates); encoder and head
    fine-tuned with separate learning rates; flips as augmentation; the
    epoch with the best val tier accuracy is kept. Train / val / test are
    the split CSVs, as for every other stage.

Output
    density_classifier/density_classifier.pt   weights (encoder, connector, head)
    density_classifier/config.json
    results_density_classifier/
        density_classifier_results.json   test tier metrics (vista_account.tier_metrics), QoS
        test_predictions.csv              per image: predicted tier and probabilities
        history.json                      per-epoch train loss, val accuracy

Usage:  python density_classifier.py
In the full pipeline:  load(), then predict_tier(model, processor, image, group)
"""
import json
import logging
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

import vista_account as va

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("DensityClassifier")


class Config:
    MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
    SEED = 42
    OUTPUT_DIR = "./density_classifier"
    RESULTS_DIR = "./results_density_classifier"
    TRAIN_CSV = "AirCop_Text_Telemetry_train.csv"
    VAL_CSV = "AirCop_Text_Telemetry_val.csv"
    TEST_CSV = "AirCop_Text_Telemetry_test.csv"
    LONGEST_EDGE = 1536
    EPOCHS = 10
    BATCH_SIZE = 4
    GRAD_ACCUM = 4
    LR_ENCODER = 2e-5
    LR_HEAD = 1e-3
    WEIGHT_DECAY = 0.01
    WARMUP_FRACTION = 0.1
    ORDINAL_SIGMA = 0.5    # soft-target width in tiers
    HIDDEN = 256
    DROPOUT = 0.1
    NUM_WORKERS = 6
    QOS_N_WARMUP = 5
    QOS_N_TRIALS = 50
    DEVICE = os.environ.get("VISTA_DEVICE", "cuda")


GROUPS = sorted(va.DEVICE_WEIGHTS)
N_TIERS = len(va.TIER_NAMES)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class DensityClassifier(nn.Module):
    def __init__(self, encoder):
        """encoder: Idefics3Model; only its vision model and connector are used."""
        super().__init__()
        encoder.text_model = nn.Identity()   # not needed; frees ~135M parameters
        self.encoder = encoder
        dim = encoder.config.text_config.hidden_size   # connector output size (576)
        self.group_embedding = nn.Embedding(len(GROUPS), 8)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * dim + 8),
            nn.Linear(2 * dim + 8, Config.HIDDEN),
            nn.GELU(),
            nn.Dropout(Config.DROPOUT),
            nn.Linear(Config.HIDDEN, N_TIERS),
        )

    def image_vector(self, pixel_values, pixel_attention_mask):
        """One image (all its tiles) -> mean and max over tiles of the mean token."""
        tiles = self.encoder.get_image_features(pixel_values.unsqueeze(0), pixel_attention_mask.unsqueeze(0))
        per_tile = tiles.mean(dim=1)
        return torch.cat([per_tile.mean(dim=0), per_tile.max(dim=0).values])

    def forward(self, pixel_values, pixel_attention_mask, group_ids):
        """pixel_values / pixel_attention_mask: lists (one entry per image; tile counts differ)."""
        vectors = torch.stack([self.image_vector(p, m) for p, m in zip(pixel_values, pixel_attention_mask)])
        features = torch.cat([vectors, self.group_embedding(group_ids).to(vectors.dtype)], dim=-1)
        return self.head(features)


def build_model(dtype):
    base = Idefics3ForConditionalGeneration.from_pretrained(Config.MODEL_ID, dtype=dtype, _attn_implementation="sdpa")
    return DensityClassifier(base.model).to(dtype)   # the new head is created in float32


def preprocess(processor, image: Image.Image):
    out = processor.image_processor([[image]], return_tensors="pt", size={"longest_edge": Config.LONGEST_EDGE})
    return out["pixel_values"][0], out["pixel_attention_mask"][0]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_rows(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["image_path"] = df["image_path"].str.replace("\\", "/", regex=False)
    df["tier"] = [va.description_tier(d, g) for d, g in zip(df["description_correct"], df["group"])]
    df["label"] = df["tier"].map(va.TIER_NAMES.index)
    df["group_id"] = df["group"].map(GROUPS.index)
    return df.reset_index(drop=True)


class TierDataset(torch.utils.data.Dataset):
    def __init__(self, df, processor, augment):
        self.df, self.processor, self.augment = df, processor, augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.augment:   # density does not depend on orientation; torch RNG differs per worker
            if torch.rand(1).item() < 0.5:
                image = ImageOps.mirror(image)
            if torch.rand(1).item() < 0.5:
                image = ImageOps.flip(image)
        pixel_values, mask = preprocess(self.processor, image)
        return pixel_values, mask, int(row["group_id"]), int(row["label"])


def collate(batch):
    pixel_values, masks, groups, labels = zip(*batch)
    return list(pixel_values), list(masks), torch.tensor(groups), torch.tensor(labels)


def soft_targets(labels):
    """Gaussian over tier distance around the true tier."""
    k = torch.arange(N_TIERS, device=labels.device).float()
    t = torch.exp(-((k[None, :] - labels[:, None].float()) ** 2) / (2 * Config.ORDINAL_SIGMA ** 2))
    return t / t.sum(dim=1, keepdim=True)


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs = []
    for pixel_values, masks, groups, _ in tqdm(loader, desc="predict", leave=False):
        pixel_values = [p.to(Config.DEVICE) for p in pixel_values]
        masks = [m.to(Config.DEVICE) for m in masks]
        with torch.autocast(Config.DEVICE, dtype=torch.bfloat16):
            logits = model(pixel_values, masks, groups.to(Config.DEVICE))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs)


def train(model, processor, train_df, val_df):
    train_loader = torch.utils.data.DataLoader(
        TierDataset(train_df, processor, augment=True), batch_size=Config.BATCH_SIZE, shuffle=True,
        num_workers=Config.NUM_WORKERS, collate_fn=collate, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        TierDataset(val_df, processor, augment=False), batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS, collate_fn=collate)

    freq = np.bincount(train_df["label"], minlength=N_TIERS).astype(float)
    class_weight = 1.0 / np.sqrt(np.maximum(freq, 1))
    class_weight = torch.tensor(class_weight / class_weight[freq > 0].mean(), dtype=torch.float32, device=Config.DEVICE)
    logger.info(f"Train tiers {dict(zip(va.TIER_NAMES, freq.astype(int)))}, class weights {class_weight.tolist()}")

    head_params = list(model.head.parameters()) + list(model.group_embedding.parameters())
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": Config.LR_ENCODER},
        {"params": head_params, "lr": Config.LR_HEAD},
    ], weight_decay=Config.WEIGHT_DECAY)
    total_steps = Config.EPOCHS * len(train_loader) // Config.GRAD_ACCUM
    warmup = int(Config.WARMUP_FRACTION * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    history, best = [], {"val_tier_accuracy": -1.0}
    for epoch in range(1, Config.EPOCHS + 1):
        model.train()
        losses = []
        optimizer.zero_grad()
        for step, (pixel_values, masks, groups, labels) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}")):
            pixel_values = [p.to(Config.DEVICE) for p in pixel_values]
            masks = [m.to(Config.DEVICE) for m in masks]
            labels = labels.to(Config.DEVICE)
            with torch.autocast(Config.DEVICE, dtype=torch.bfloat16):
                logits = model(pixel_values, masks, groups.to(Config.DEVICE))
            per_image = -(soft_targets(labels) * F.log_softmax(logits.float(), dim=1)).sum(dim=1)
            loss = (per_image * class_weight[labels]).mean()
            (loss / Config.GRAD_ACCUM).backward()
            losses.append(loss.item())
            if (step + 1) % Config.GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_pred = predict(model, val_loader).argmax(axis=1)
        val_acc = float((val_pred == val_df["label"].values).mean())
        val_mae = float(np.abs(val_pred - val_df["label"].values).mean())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_tier_accuracy": val_acc, "val_tier_mae": val_mae})
        logger.info(f"epoch {epoch}: {history[-1]}")
        if (val_acc, -val_mae) > (best["val_tier_accuracy"], -best.get("val_tier_mae", 0.0)):
            best = dict(history[-1])
            torch.save(model.state_dict(), f"{Config.OUTPUT_DIR}/density_classifier.pt")
            logger.info(f"  saved (best so far)")
    return history, best


@torch.no_grad()
def benchmark(model, processor, paths, groups):
    """Single-image latency (preprocessing + forward) and peak GPU memory."""
    model.eval()

    def one(path, group):
        predict_tier(model, processor, Image.open(path).convert("RGB"), group)

    for p, g in zip(paths[:Config.QOS_N_WARMUP], groups):
        one(p, g)
    torch.cuda.reset_peak_memory_stats()
    lats = []
    for p, g in zip(paths, groups):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        one(p, g)
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000)
    lats = np.array(lats)
    return {"mean_latency_ms": float(lats.mean()), "p50_latency_ms": float(np.percentile(lats, 50)),
            "p95_latency_ms": float(np.percentile(lats, 95)), "n_trials": int(len(lats)),
            "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024 ** 2}


# --------------------------------------------------------------------------
# Inference API (full pipeline)
# --------------------------------------------------------------------------
def load(path: str = Config.OUTPUT_DIR, device: str = Config.DEVICE):
    """bf16 classifier for inference, and the processor."""
    processor = AutoProcessor.from_pretrained(Config.MODEL_ID)
    model = build_model(torch.bfloat16)
    model.load_state_dict(torch.load(f"{path}/density_classifier.pt", map_location="cpu"))
    return model.to(device).eval(), processor


@torch.no_grad()
def predict_probs(model, processor, image: Image.Image, group: str) -> np.ndarray:
    """Tier probabilities of one image."""
    pixel_values, mask = preprocess(processor, image)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    groups = torch.tensor([GROUPS.index(group)], device=device)
    logits = model([pixel_values.to(device, dtype)], [mask.to(device)], groups)
    return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()


def predict_tier(model, processor, image: Image.Image, group: str) -> str:
    return va.TIER_NAMES[int(predict_probs(model, processor, image, group).argmax())]


# --------------------------------------------------------------------------
def main():
    random.seed(Config.SEED)
    np.random.seed(Config.SEED)
    torch.manual_seed(Config.SEED)
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)

    train_df, val_df, test_df = (load_rows(p) for p in (Config.TRAIN_CSV, Config.VAL_CSV, Config.TEST_CSV))
    logger.info(f"Images: train {len(train_df)}, val {len(val_df)}, test {len(test_df)}")
    processor = AutoProcessor.from_pretrained(Config.MODEL_ID)

    model = build_model(torch.float32).to(Config.DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    history, best = train(model, processor, train_df, val_df)
    with open(f"{Config.RESULTS_DIR}/history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(f"{Config.OUTPUT_DIR}/config.json", "w") as f:
        json.dump({"model_id": Config.MODEL_ID, "tiers": va.TIER_NAMES, "groups": GROUPS,
                   "longest_edge": Config.LONGEST_EDGE, "best_epoch": best["epoch"]}, f, indent=2)
    del model
    torch.cuda.empty_cache()

    # ---- Test: best epoch, bf16 as deployed ----
    model, processor = load()
    test_loader = torch.utils.data.DataLoader(
        TierDataset(test_df, processor, augment=False), batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS, collate_fn=collate)
    probs = predict(model, test_loader)
    pred = [va.TIER_NAMES[i] for i in probs.argmax(axis=1)]
    out = test_df[["image_path", "group", "tier"]].assign(pred_tier=pred)
    for i, t in enumerate(va.TIER_NAMES):
        out[f"prob_{t}"] = probs[:, i]
    out.to_csv(f"{Config.RESULTS_DIR}/test_predictions.csv", index=False)

    results = {"n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
               "total_params": int(n_params), "best_epoch": best["epoch"],
               "best_val_tier_accuracy": best["val_tier_accuracy"],
               "test": va.tier_metrics(list(zip(pred, test_df["tier"], test_df["group"]))),
               "weights_disk_mb": os.path.getsize(f"{Config.OUTPUT_DIR}/density_classifier.pt") / 1024 ** 2}
    rng = np.random.default_rng(Config.SEED)
    idx = rng.choice(len(test_df), size=min(Config.QOS_N_TRIALS, len(test_df)), replace=False)
    results["qos_bf16"] = benchmark(model, processor, test_df["image_path"].values[idx].tolist(),
                                    test_df["group"].values[idx].tolist())
    with open(f"{Config.RESULTS_DIR}/density_classifier_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Test tier accuracy {results['test']['tier_accuracy']:.3f} "
                f"(within one {results['test']['tier_within_one_accuracy']:.3f}); "
                f"written to {Config.RESULTS_DIR}/density_classifier_results.json")


if __name__ == "__main__":
    main()
