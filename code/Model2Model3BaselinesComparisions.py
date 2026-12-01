"""
Stage 2 library and reference-trained cross-encoders.

Model 2 is the self check f_s (account vs telemetry), Model 3 the joint check (account vs
telemetry + co-observer account); both are DeBERTa-v3-small cross-encoders. This script trains
them on the reference descriptions of the scene-level split written by build_scene_splits.py
(AirCop_Text_Telemetry_train.csv / _val.csv / _test.csv), seeds 42-44, and evaluates the verifier
baselines. The deployed checks (mix training) are trained by caption_stage2.py, and Model 3 with
evidence-replay negatives (the peer check f_p) by coobserver_experiment.py; both reuse this module.

Pairs per image (code names; paper C4 = code C5, see the README):
    C1  description_correct + genuine telemetry      label 1 (match)
    C2  description_wrong   + genuine telemetry      label 0 (wrong description)
    C3  description_correct + fabricated telemetry   label 0 (L1 fabrication; Real-2 test images)
    C4  description_wrong   + fabricated telemetry   no label; only the rate of "match" is reported
    C5  description_correct + swapped telemetry      label 0 (L1 swap: another scene's genuine
                                                     telemetry of a different density tier)
Train / val: C1, C2, C5. Test: all five. The swapped telemetry comes from the same split only, and
the fabricated ns-3 telemetry (C3) is never used for training, so C3 stays an unseen attack.
C5 makes the telemetry necessary: with C1 / C2 alone, every mismatch could be spotted from the
description.

Tier hint: every description is prefixed with "Expected density from description: <tier>."
(vista_account.py), the density tier of that description (correct or wrong). In the deployed
pipeline the tier comes from the image (density estimator), not from the description.

Fabricated telemetry is also reported on supra-resolution forgeries only (real_forged_supra_*):
those whose density tier differs from the genuine telemetry's. A sub-resolution forgery stays in
the genuine tier, so no check at tier resolution can separate it.

Headline metrics (accuracy / f1 / precision / recall / roc_auc) are on C1+C2; per-condition
accuracies, per-group genuine accuracy and two telemetry views on the same correct descriptions
(C1 vs C5, C1 vs C3) are reported as well. For Model 3 the co-observer account is the genuine
one in every condition, so only the description or the telemetry changes.

Verifier baselines: majority class, lexical cosine (TF-IDF), tier rule, count rule, zero-shot
SmolLM2-1.7B-Instruct. Latency of the cross-encoders in bf16 and int4 (torchao).

Output: saved_cross_encoder_model{2,3}_tier/seed42/, results_model2_model3_tier/
Usage:  python Model2Model3BaselinesComparisions.py
"""
import os
import re
import gc
import json
import time
import logging
from typing import Dict, List, Any, Optional, Tuple

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, confusion_matrix,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EvalPrediction,
)

try:
    from torchao.quantization import quantize_, int4_weight_only
    AO_AVAILABLE = True
except ImportError:
    AO_AVAILABLE = False

import vista_account as va  # device model, density tiers, hints (shared with Stage 1 and the full pipeline)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("Model2Model3Pipeline")

RUN_TAG = "tier"
SUFFIX = f"_{RUN_TAG}"
RESULTS_DIR = f"./results_model2_model3{SUFFIX}"
os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
class Config:
    TRAIN_CSV = "AirCop_Text_Telemetry_train.csv"
    VAL_CSV = "AirCop_Text_Telemetry_val.csv"
    TEST_CSV = "AirCop_Text_Telemetry_test.csv"
    MODEL_NAME = "microsoft/deberta-v3-small"

    MODEL2_OUTPUT_DIR = f"./saved_cross_encoder_model2{SUFFIX}"
    MODEL3_OUTPUT_DIR = f"./saved_cross_encoder_model3{SUFFIX}"
    MODEL2_MAX_LEN = 256
    MODEL3_MAX_LEN = 384

    GEN_SLM_MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    GEN_SLM_MAX_NEW_TOKENS = 6

    SEEDS = [42, 43, 44]
    CANONICAL_SEED = 42  # used for confusion matrix, McNemar, error overlap, QoS

    PAIR_SEED = 42  # shuffles pair order only; the split is fixed by the CSVs
    SWAP_SEED = 42  # which donor image's telemetry each C5 pair gets
    HINT = "tier"   # "Expected density from description: <tier>." prefixed to every description

    QOS_N_WARMUP = 20
    QOS_N_TRIALS = 200
    GEN_SLM_QOS_N_TRIALS = 50  # generative decoding is slower; smaller sample
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


DENSITY_TIER_PATTERN = re.compile(r"reports\s+([a-zA-Z]+)\s+density", re.IGNORECASE)

# condition -> (description column, telemetry column, label; None = unlabeled)
CONDITIONS = {
    "C1": ("description_correct", "telemetry_text", 1),
    "C2": ("description_wrong", "telemetry_text", 0),
    "C3": ("description_correct", "telemetry_text_wrong", 0),
    "C4": ("description_wrong", "telemetry_text_wrong", None),
    "C5": ("description_correct", "telemetry_text_swapped", 0),
}
GENUINE = ["C1", "C2"]
TRAIN_CONDITIONS = ["C1", "C2", "C5"]
TEST_CONDITIONS = ["C1", "C2", "C3", "C4", "C5"]
REQUIRED_COLUMNS = ["telemetry_text", "description_correct", "description_wrong",
                    "next_drone_scene_description"]

DEVICE_WEIGHTS = va.DEVICE_WEIGHTS
DEVICE_BASELINE = va.DEVICE_BASELINE
expected_devices = va.expected_devices
EXPECTED_COLUMN = {"description_correct": "expected_devices_correct",
                   "description_wrong": "expected_devices_wrong"}
REPORTED_PATTERN = re.compile(r"(\d+) active connections")


def reported_devices(telemetry: str) -> int:
    """Device count stated in a telemetry sentence ("no active connections" -> 0)."""
    m = REPORTED_PATTERN.search(str(telemetry))
    return int(m.group(1)) if m else 0


def density_tier(text) -> str:
    """Device density is embedded in the telemetry text as "reports {tier}
    density"; 'unknown' when it doesn't match."""
    m = DENSITY_TIER_PATTERN.search(str(text))
    return m.group(1).lower() if m else "unknown"


# --------------------------------------------------------------------------
# 1. DATA: shared scene-level split, read from the split CSVs
# --------------------------------------------------------------------------
def load_split(path: str) -> pd.DataFrame:
    """Rows usable by BOTH models (all four text columns present), so
    Model 2 and Model 3 see exactly the same images."""
    df = pd.read_csv(path)
    usable = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    usable["telemetry_text_wrong"] = usable["telemetry_text_wrong"].fillna("")
    add_swapped_telemetry(usable, Config.SWAP_SEED)
    for desc_col, exp_col in EXPECTED_COLUMN.items():
        usable[exp_col] = [expected_devices(d, g) for d, g in zip(usable[desc_col], usable["group"])]
    logger.info(f"{path}: {len(usable)}/{len(df)} images usable "
                f"({(usable['telemetry_text_wrong'] != '').sum()} with forged telemetry, "
                f"{(usable['telemetry_text_swapped'] != '').sum()} with swapped telemetry)")
    return usable


def add_swapped_telemetry(df: pd.DataFrame, seed: int) -> None:
    """telemetry_text_swapped (C5): for each image, the genuine telemetry of
    another image of the same split and subset (Real / Sim3 / Sim5), from a
    different scene and a different density tier, so it contradicts the
    image's own description. Uses only this split's own genuine telemetry,
    so nothing crosses splits. Empty when no such donor exists."""
    rng = np.random.default_rng(seed)
    groups = df["group"].values
    scenes = df["scene_key"].values
    tiers = df["telemetry_text"].map(density_tier).values
    telemetry = df["telemetry_text"].values
    swapped = []
    for group, scene, tier in zip(groups, scenes, tiers):
        donors = np.flatnonzero((groups == group) & (scenes != scene) & (tiers != tier))
        swapped.append(telemetry[rng.choice(donors)] if len(donors) else "")
    df["telemetry_text_swapped"] = swapped


def balance_positives(pairs: pd.DataFrame) -> pd.DataFrame:
    """Training has one positive (C1) and two negatives (C2, C5) per image;
    repeat randomly chosen C1 pairs so both classes carry equal weight."""
    pos = pairs[pairs["label"] == 1]
    extra = int((pairs["label"] == 0).sum()) - len(pos)
    if extra <= 0:
        return pairs
    repeats = pos.sample(n=extra, replace=extra > len(pos), random_state=Config.PAIR_SEED)
    out = pd.concat([pairs, repeats]).sample(frac=1, random_state=Config.PAIR_SEED)
    logger.info(f"Balanced training pairs: +{extra} repeated C1 pairs -> {len(out)} pairs")
    return out.reset_index(drop=True)


def build_pairs(df: pd.DataFrame, conditions: List[str], text_b_builder) -> pd.DataFrame:
    """One pair per (image, condition). Forged/swapped conditions only for
    images that have that telemetry. text_b_builder(df, telemetry_column) ->
    Series, so Model 2 and Model 3 differ only there. density_tier is that
    of the telemetry actually used in the pair, genuine_tier that of the
    image's genuine telemetry. expected_devices / expected_tier (from the
    pair's own description) and reported_devices (from its telemetry) are
    kept for the rule baselines; the tier hint is prefixed to text_a (it goes
    first, so truncation, which cuts the end, never removes it)."""
    parts = []
    for cond in conditions:
        desc_col, tel_col, label = CONDITIONS[cond]
        sub = df if tel_col == "telemetry_text" else df[df[tel_col] != ""]
        if sub.empty:
            continue
        expected = sub[EXPECTED_COLUMN[desc_col]].values
        expected_tier = [va.tier_of(n) for n in expected]
        text_a = [va.with_tier_hint(d, t) for d, t in zip(sub[desc_col].values, expected_tier)]
        parts.append(pd.DataFrame({
            "text_a": text_a,
            "text_b": text_b_builder(sub, tel_col).values,
            "expected_devices": expected,
            "expected_tier": expected_tier,
            "reported_devices": sub[tel_col].map(reported_devices).values,
            "label": -1 if label is None else label,
            "condition": cond,
            "image_path": sub["image_path"].values,
            "group": sub["group"].values,
            "density_tier": sub[tel_col].map(density_tier).values,
            "genuine_tier": sub["telemetry_text"].map(density_tier).values,
        }))
    pairs = pd.concat(parts).sample(frac=1, random_state=Config.PAIR_SEED).reset_index(drop=True)
    logger.info(f"Pairs per condition: {pairs['condition'].value_counts().sort_index().to_dict()}")
    return pairs


def model2_text_b(df: pd.DataFrame, tel_col: str = "telemetry_text") -> pd.Series:
    return df[tel_col]


def model3_text_b(df: pd.DataFrame, tel_col: str = "telemetry_text") -> pd.Series:
    return "Telemetry: " + df[tel_col] + " | Next UAV State: " + df["next_drone_scene_description"]


# --------------------------------------------------------------------------
# 2. DATASET / METRICS
# --------------------------------------------------------------------------
class PairDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        # Unlabeled pairs (C4, label -1) get a placeholder 0; they are
        # excluded from every metric by condition_metrics().
        item["labels"] = max(int(self.labels[idx]), 0)
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics_fn(p: EvalPrediction) -> Dict[str, float]:
    logits = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(p.label_ids, preds),
        "f1": f1_score(p.label_ids, preds, average="binary"),
        "precision": precision_score(p.label_ids, preds, average="binary"),
        "recall": recall_score(p.label_ids, preds, average="binary"),
        "roc_auc": roc_auc_score(p.label_ids, probs[:, 1]),
    }


def condition_metrics(pred_df: pd.DataFrame) -> Dict[str, float]:
    """pred_df: test pairs with true_label, pred_label and optionally
    pred_prob_match.

    - accuracy / f1 / precision / recall / roc_auc : genuine test (C1+C2),
      same definition as before; f1/precision/recall are for 'match'.
    - C1/C2/C3/C5_accuracy : per condition. C3/C5_accuracy is the share of
      forged/swapped-telemetry pairs flagged as mismatch.
    - C4_pred_match_rate : share of C4 pairs predicted 'match' (unlabeled).
    - real_genuine_* : Real images, C1+C2.
    - real_forged_*  : Real images, C1+C3 (same correct description with
      genuine vs forged telemetry); mismatch_f1/recall treat 'mismatch'
      as the positive class, i.e. forged-telemetry detection.
    - telemetry_swap_* : all subsets, C1+C5 (same correct description with
      genuine vs another image's telemetry), same definitions.
    - <group>_genuine_accuracy : C1+C2 per subset.
    """
    def binary(df, with_auc):
        y, p = df["true_label"].values, df["pred_label"].values
        out = {
            "accuracy": accuracy_score(y, p),
            "f1": f1_score(y, p, zero_division=0),
            "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
        }
        if with_auc and "pred_prob_match" in df and len(set(y)) == 2:
            out["roc_auc"] = roc_auc_score(y, df["pred_prob_match"].values)
        return out

    genuine = pred_df[pred_df["condition"].isin(GENUINE)]
    metrics = binary(genuine, with_auc=True)

    for cond in ("C1", "C2", "C3", "C5"):
        sub = pred_df[pred_df["condition"] == cond]
        if len(sub):
            metrics[f"{cond}_accuracy"] = accuracy_score(sub["true_label"], sub["pred_label"])
    c4 = pred_df[pred_df["condition"] == "C4"]
    if len(c4):
        metrics["C4_pred_match_rate"] = float((c4["pred_label"] == 1).mean())

    def telemetry_view(prefix, df, attack):
        """Same correct descriptions, genuine (C1) vs attack telemetry."""
        view = df[df["condition"].isin(["C1", attack])]
        if view["condition"].nunique() < 2:
            return
        y, p = view["true_label"], view["pred_label"]
        metrics[f"{prefix}_accuracy"] = accuracy_score(y, p)
        metrics[f"{prefix}_mismatch_f1"] = f1_score(y, p, pos_label=0, zero_division=0)
        metrics[f"{prefix}_mismatch_recall"] = recall_score(y, p, pos_label=0, zero_division=0)
        if "pred_prob_match" in view:
            metrics[f"{prefix}_roc_auc"] = roc_auc_score(y, view["pred_prob_match"])

    real = pred_df[pred_df["group"] == "Real_2_UAVs"]
    real_genuine = real[real["condition"].isin(GENUINE)]
    if len(real_genuine):
        metrics["real_genuine_accuracy"] = accuracy_score(real_genuine["true_label"], real_genuine["pred_label"])
    telemetry_view("real_forged", real, "C3")
    telemetry_view("telemetry_swap", pred_df, "C5")
    if "genuine_tier" in pred_df:
        # supra-resolution forgeries only: forged tier differs from the genuine one
        sub_resolution = (pred_df["condition"] == "C3") & (pred_df["density_tier"] == pred_df["genuine_tier"])
        supra = pred_df[(pred_df["condition"] == "C3") & ~sub_resolution]
        if len(supra):
            metrics["C3_supra_accuracy"] = accuracy_score(supra["true_label"], supra["pred_label"])
            metrics["C3_supra_n"] = len(supra)
            metrics["C3_sub_resolution_n"] = int(sub_resolution.sum())
        telemetry_view("real_forged_supra", real[~sub_resolution[real.index]], "C3")

    for group, sub in genuine.groupby("group"):
        metrics[f"{group}_genuine_accuracy"] = accuracy_score(sub["true_label"], sub["pred_label"])
    return {k: float(v) for k, v in metrics.items()}


def with_predictions(pairs: pd.DataFrame, preds, probs=None) -> pd.DataFrame:
    out = pairs.copy().reset_index(drop=True)
    out["true_label"] = out["label"]
    out["pred_label"] = np.asarray(preds).astype(int)
    if probs is not None:
        out["pred_prob_match"] = probs
    return out


# --------------------------------------------------------------------------
# 3. TRAIN + EVAL CROSS-ENCODER (one variant, one seed)
# --------------------------------------------------------------------------
def train_and_eval(
    variant: str, seed: int, train_pairs: pd.DataFrame, val_pairs: pd.DataFrame,
    test_pairs: pd.DataFrame, max_len: int, output_dir: str, save_model: bool,
) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)

    def tokenize(df):
        return tokenizer(df["text_a"].tolist(), df["text_b"].tolist(),
                          padding=False, truncation=True, max_length=max_len)

    train_ds = PairDataset(tokenize(train_pairs), train_pairs["label"].tolist())
    val_ds = PairDataset(tokenize(val_pairs), val_pairs["label"].tolist())
    test_ds = PairDataset(tokenize(test_pairs), test_pairs["label"].tolist())

    # Weights stay in fp32; bf16=True in TrainingArguments runs the maths in
    # bf16 (mixed precision). Runs 1-3 loaded the weights themselves in bf16:
    # an AdamW step (~lr = 2e-5) is below bf16's resolution for typical
    # weights (~2e-4 at 0.05), so the pretrained encoder barely changed and
    # only the new classifier head learned.
    model = AutoModelForSequenceClassification.from_pretrained(
        Config.MODEL_NAME, num_labels=2, dtype=torch.float32,
        attn_implementation="eager",
    )

    training_args = TrainingArguments(
        output_dir=f"./tmp_train_{variant}{SUFFIX}_seed{seed}",
        num_train_epochs=3,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        bf16=torch.cuda.is_available(),
        tf32=torch.cuda.is_available(),
        optim="adamw_torch_fused",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=10,
        report_to="none",
        remove_unused_columns=False,
        seed=seed,
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,  # checkpoint selection on VAL only
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics_fn,
    )
    logger.info(f"=== Training {variant}, seed={seed} ===")
    trainer.train()

    # Final report is on TEST (all conditions), never used for checkpoint selection
    test_output = trainer.predict(test_ds)
    logits = test_output.predictions[0] if isinstance(test_output.predictions, tuple) else test_output.predictions
    probs = torch.softmax(torch.tensor(logits).float(), dim=1).numpy()
    preds = np.argmax(logits, axis=1)

    pred_df = with_predictions(test_pairs, preds, probs[:, 1])
    result = {"metrics": condition_metrics(pred_df)}

    if save_model:
        model_save_path = f"{output_dir}/seed{seed}"
        trainer.save_model(model_save_path)
        tokenizer.save_pretrained(model_save_path)
        result["model_path"] = model_save_path

        genuine = pred_df[pred_df["condition"].isin(GENUINE)]
        result["confusion_matrix"] = confusion_matrix(
            genuine["true_label"], genuine["pred_label"], labels=[0, 1]).tolist()

        pred_path = f"{RESULTS_DIR}/{variant}_test_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        result["predictions_path"] = pred_path

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    return result


# --------------------------------------------------------------------------
# 4. NON-LEARNED BASELINES
# --------------------------------------------------------------------------
def majority_baseline(train_pairs: pd.DataFrame, test_pairs: pd.DataFrame) -> Dict[str, float]:
    majority_label = int(train_pairs["label"].mode()[0])
    preds = np.full(len(test_pairs), majority_label)
    return condition_metrics(with_predictions(test_pairs, preds))


def lexical_cosine_baseline(train_pairs, val_pairs, test_pairs) -> Dict[str, float]:
    vectorizer = TfidfVectorizer(max_features=5000)
    corpus = pd.concat([train_pairs["text_a"], train_pairs["text_b"]]).tolist()
    vectorizer.fit(corpus)

    def sims(df):
        a_vec = vectorizer.transform(df["text_a"].tolist())
        b_vec = vectorizer.transform(df["text_b"].tolist())
        return np.array([cosine_similarity(a_vec[i], b_vec[i])[0, 0] for i in range(a_vec.shape[0])])

    val_sims = sims(val_pairs)
    val_labels = val_pairs["label"].values
    best_thresh, best_f1 = 0.5, -1
    for t in np.arange(0.0, 1.01, 0.01):
        preds = (val_sims >= t).astype(int)
        f1 = f1_score(val_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    test_sims = sims(test_pairs)
    preds = (test_sims >= best_thresh).astype(int)
    metrics = condition_metrics(with_predictions(test_pairs, preds, test_sims))
    metrics["tuned_threshold"] = float(best_thresh)
    return metrics


def count_rule_baseline(val_pairs, test_pairs) -> Dict[str, float]:
    """Non-learned: 'match' when the device count expected from the
    description is within a relative tolerance of the telemetry's reported
    count. Tolerance tuned on VAL (best F1), then applied to TEST. Partly
    circular on this dataset: the telemetry counts were generated with the
    same parser and device model."""
    def rel_diff(df):
        exp, rep = df["expected_devices"].values, df["reported_devices"].values
        return np.abs(exp - rep) / np.maximum(rep, 1)

    val_diff, val_labels = rel_diff(val_pairs), val_pairs["label"].values
    best_tol, best_f1 = 0.0, -1.0
    for tol in np.arange(0.0, 1.01, 0.01):
        f1 = f1_score(val_labels, (val_diff <= tol).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_tol = f1, tol
    test_diff = rel_diff(test_pairs)
    preds = (test_diff <= best_tol).astype(int)
    metrics = condition_metrics(with_predictions(test_pairs, preds, 1.0 / (1.0 + test_diff)))
    metrics["tuned_tolerance"] = float(best_tol)
    return metrics


def tier_rule_baseline(test_pairs) -> Dict[str, float]:
    """Non-learned, nothing tuned: 'match' when the density tier expected from
    the description equals the telemetry's reported tier. The check of the
    paper at tier resolution; partly circular like the count rule."""
    same = (test_pairs["expected_tier"] == test_pairs["density_tier"]).values
    distance = [va.tier_distance(e, t) if t in va.TIER_NAMES else len(va.TIER_NAMES)
                for e, t in zip(test_pairs["expected_tier"], test_pairs["density_tier"])]
    return condition_metrics(with_predictions(test_pairs, same.astype(int), 1.0 / (1.0 + np.array(distance))))


# --------------------------------------------------------------------------
# 5. GENERATIVE SLM BASELINE (zero-shot, prompted)
# --------------------------------------------------------------------------
class GenerativeSLMBaseline:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(Config.GEN_SLM_MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            Config.GEN_SLM_MODEL_ID, dtype=torch.bfloat16, device_map="auto",
        )
        self.model.eval()

    @torch.no_grad()
    def predict_one(self, text_a: str, text_b: str) -> Optional[int]:
        """Returns 1 (match), 0 (mismatch), or None if unparseable."""
        prompt = (
            f"Description: {text_a}\n"
            f"Telemetry: {text_b}\n"
            "Does the description match the telemetry report? "
            "Answer with exactly one word: MATCH or MISMATCH."
        )
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(Config.DEVICE)
        out = self.model.generate(
            **inputs, max_new_tokens=Config.GEN_SLM_MAX_NEW_TOKENS, do_sample=False,
        )
        response = self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip().upper()
        if "MISMATCH" in response:
            return 0
        if "MATCH" in response:
            return 1
        return None

    def evaluate(self, test_pairs: pd.DataFrame, variant_tag: str) -> Dict[str, Any]:
        preds, unparseable_mask = [], []
        logger.info(f"[GenSLM:{variant_tag}] evaluating {len(test_pairs)} test pairs...")
        for _, row in test_pairs.iterrows():
            pred = self.predict_one(row["text_a"], row["text_b"])
            unparseable_mask.append(pred is None)
            preds.append(pred if pred is not None else 0)  # documented fallback, tracked below

        pred_df = with_predictions(test_pairs, preds)
        pred_df["unparseable"] = unparseable_mask
        metrics = condition_metrics(pred_df)
        metrics["n_unparseable"] = int(np.sum(unparseable_mask))
        metrics["n_total"] = int(len(test_pairs))

        pred_path = f"{RESULTS_DIR}/genslm_{variant_tag}_test_predictions.csv"
        pred_df.to_csv(pred_path, index=False)

        return {"metrics": metrics, "predictions_path": pred_path}

    def benchmark_qos(self, test_pairs: pd.DataFrame, variant_tag: str) -> Dict[str, Any]:
        rng = np.random.default_rng(42)
        n = min(Config.GEN_SLM_QOS_N_TRIALS, len(test_pairs))
        idx = rng.choice(len(test_pairs), size=n, replace=len(test_pairs) < n)
        sample = test_pairs.iloc[idx].reset_index(drop=True)

        prepared = []
        for _, row in sample.iterrows():
            prompt = (
                f"Description: {row['text_a']}\nTelemetry: {row['text_b']}\n"
                "Does the description match the telemetry report? "
                "Answer with exactly one word: MATCH or MISMATCH."
            )
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prepared.append(self.tokenizer(text, return_tensors="pt").to(Config.DEVICE))

        with torch.no_grad():
            for i in range(min(5, len(prepared))):
                _ = self.model.generate(**prepared[i], max_new_tokens=Config.GEN_SLM_MAX_NEW_TOKENS, do_sample=False)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        latencies = []
        with torch.no_grad():
            for inputs in prepared:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                _ = self.model.generate(**inputs, max_new_tokens=Config.GEN_SLM_MAX_NEW_TOKENS, do_sample=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - start) * 1000)

        lats = np.array(latencies)
        result = {
            "mean_latency_ms": float(np.mean(lats)),
            "p50_latency_ms": float(np.percentile(lats, 50)),
            "p95_latency_ms": float(np.percentile(lats, 95)),
            "p99_latency_ms": float(np.percentile(lats, 99)),
            "peak_vram_mb": (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
            "note": "Generative decoding (multi-token, autoregressive); NOT directly "
                    "comparable to single-forward-pass classification latency of Model 2/3.",
        }
        pd.DataFrame({"config": f"genslm_{variant_tag}", "latency_ms": lats}).to_csv(
            f"{RESULTS_DIR}/genslm_qos_raw.csv", mode="a",
            header=not os.path.exists(f"{RESULTS_DIR}/genslm_qos_raw.csv"), index=False,
        )
        return result

    def free(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# 6. PER-DENSITY-TIER ACCURACY (density_tier already carried in predictions CSV)
# --------------------------------------------------------------------------
def per_tier_accuracy(pred_csv_path: str) -> Dict[str, float]:
    """Genuine test pairs (C1+C2) only."""
    preds = pd.read_csv(pred_csv_path)
    preds = preds[preds["condition"].isin(GENUINE)]
    out = {}
    for tier, group in preds.groupby("density_tier"):
        out[str(tier)] = float(accuracy_score(group["true_label"], group["pred_label"]))
    return out


# --------------------------------------------------------------------------
# 7. QoS PROFILER FOR CROSS-ENCODERS — real, varied test examples
# --------------------------------------------------------------------------
def benchmark_qos(model_path: str, test_pairs: pd.DataFrame, max_len: int,
                   variant: str, quantized: bool) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="eager",
    ).to(Config.DEVICE)

    tag = f"{variant}_{'int4_compiled' if quantized else 'bf16'}"

    if quantized:
        if not AO_AVAILABLE:
            logger.warning(f"torchao not available; skipping {tag} QoS run.")
            return {}
        quantize_(model, int4_weight_only())
        model = torch.compile(model, mode="reduce-overhead")
    model.eval()

    rng = np.random.default_rng(42)
    idx = rng.choice(len(test_pairs), size=min(Config.QOS_N_TRIALS, len(test_pairs)),
                      replace=len(test_pairs) < Config.QOS_N_TRIALS)
    sample = test_pairs.iloc[idx].reset_index(drop=True)

    # Fixed-length inputs (padded to max_len) for both bf16 and int4: with
    # variable lengths, torch.compile recompiles for every new shape.
    prepared = [
        tokenizer(row["text_a"], row["text_b"], return_tensors="pt", truncation=True,
                   max_length=max_len, padding="max_length").to(Config.DEVICE)
        for _, row in sample.iterrows()
    ]

    with torch.no_grad():
        for i in range(Config.QOS_N_WARMUP):
            _ = model(**prepared[i % len(prepared)])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    latencies = []
    with torch.no_grad():
        for inputs in prepared:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(**inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) * 1000)

    lats = np.array(latencies)
    result = {
        "mean_latency_ms": float(np.mean(lats)),
        "p50_latency_ms": float(np.percentile(lats, 50)),
        "p95_latency_ms": float(np.percentile(lats, 95)),
        "p99_latency_ms": float(np.percentile(lats, 99)),
        "peak_vram_mb": (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
        # Size of the saved bf16 checkpoint; int4 is applied in memory at load
        # time, so this is NOT an int4 file size.
        "checkpoint_disk_mb": dir_size_mb(model_path),
        "input_length_tokens": max_len,
    }
    pd.DataFrame({"config": tag, "latency_ms": lats}).to_csv(
        f"{RESULTS_DIR}/{variant}_qos_raw.csv", mode="a",
        header=not os.path.exists(f"{RESULTS_DIR}/{variant}_qos_raw.csv"), index=False,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 ** 2)


# --------------------------------------------------------------------------
# 8. GENERIC PAIRED COMPARISON (McNemar + error overlap)
# --------------------------------------------------------------------------
def paired_comparison(pred_csv_a: str, pred_csv_b: str, name_a: str, name_b: str) -> Dict[str, Any]:
    """Over all labeled test pairs (C1, C2, C3); C4 has no label."""
    a = pd.read_csv(pred_csv_a)
    b = pd.read_csv(pred_csv_b)
    a, b = a[a["condition"] != "C4"], b[b["condition"] != "C4"]

    merged = a.merge(b, on=["image_path", "condition", "true_label"], suffixes=("_a", "_b"))
    if len(merged) == 0:
        logger.warning(f"No overlapping test examples between {name_a} and {name_b}; skipping.")
        return {"error": "no_overlap"}

    a_correct = (merged["pred_label_a"] == merged["true_label"])
    b_correct = (merged["pred_label_b"] == merged["true_label"])

    both_right = int((a_correct & b_correct).sum())
    both_wrong = int((~a_correct & ~b_correct).sum())
    a_right_b_wrong = int((a_correct & ~b_correct).sum())
    a_wrong_b_right = int((~a_correct & b_correct).sum())

    n_discordant = a_right_b_wrong + a_wrong_b_right
    p_value = stats.binomtest(min(a_right_b_wrong, a_wrong_b_right), n_discordant, 0.5).pvalue if n_discordant > 0 else 1.0

    return {
        "comparison": f"{name_a} vs {name_b}",
        "n_test_examples": int(len(merged)),
        "both_right": both_right,
        "both_wrong": both_wrong,
        f"{name_a}_right_{name_b}_wrong": a_right_b_wrong,
        f"{name_a}_wrong_{name_b}_right": a_wrong_b_right,
        "mcnemar_p_value": float(p_value),
    }


# --------------------------------------------------------------------------
# 9. MAIN
# --------------------------------------------------------------------------
def main():
    train_df = load_split(Config.TRAIN_CSV)
    val_df = load_split(Config.VAL_CSV)
    test_df = load_split(Config.TEST_CSV)

    # Train / val: C1, C2, C5 (training balanced). Test: all conditions.
    m2_train = balance_positives(build_pairs(train_df, TRAIN_CONDITIONS, model2_text_b))
    m2_val = build_pairs(val_df, TRAIN_CONDITIONS, model2_text_b)
    m2_test = build_pairs(test_df, TEST_CONDITIONS, model2_text_b)

    m3_train = balance_positives(build_pairs(train_df, TRAIN_CONDITIONS, model3_text_b))
    m3_val = build_pairs(val_df, TRAIN_CONDITIONS, model3_text_b)
    m3_test = build_pairs(test_df, TEST_CONDITIONS, model3_text_b)

    all_results: Dict[str, Any] = {"model2": {"per_seed": {}}, "model3": {"per_seed": {}}}

    # ---- Multi-seed training, Model 2 and Model 3 ----
    for variant, train_p, val_p, test_p, max_len, out_dir in [
        ("model2", m2_train, m2_val, m2_test, Config.MODEL2_MAX_LEN, Config.MODEL2_OUTPUT_DIR),
        ("model3", m3_train, m3_val, m3_test, Config.MODEL3_MAX_LEN, Config.MODEL3_OUTPUT_DIR),
    ]:
        for seed in Config.SEEDS:
            save_model = (seed == Config.CANONICAL_SEED)
            res = train_and_eval(variant, seed, train_p, val_p, test_p, max_len, out_dir, save_model)
            all_results[variant]["per_seed"][str(seed)] = res["metrics"]
            if save_model:
                all_results[variant]["confusion_matrix"] = res["confusion_matrix"]
                all_results[variant]["model_path"] = res["model_path"]
                all_results[variant]["predictions_path"] = res["predictions_path"]

        seed_metrics = list(all_results[variant]["per_seed"].values())
        for key in seed_metrics[0]:
            vals = [m[key] for m in seed_metrics]
            all_results[variant][f"{key}_mean"] = float(np.mean(vals))
            all_results[variant][f"{key}_std"] = float(np.std(vals))

    # ---- Non-learned baselines ----
    all_results["baseline_majority"] = majority_baseline(m2_train, m2_test)
    all_results["baseline_lexical_cosine_model2"] = lexical_cosine_baseline(m2_train, m2_val, m2_test)
    all_results["baseline_lexical_cosine_model3"] = lexical_cosine_baseline(m3_train, m3_val, m3_test)
    all_results["baseline_count_rule"] = count_rule_baseline(m2_val, m2_test)
    all_results["baseline_tier_rule"] = tier_rule_baseline(m2_test)
    all_results["config"] = {"run_tag": RUN_TAG, "hint": Config.HINT, "count_hint": False,
                             "training_precision": "fp32 weights + bf16 mixed precision",
                             "train_conditions": TRAIN_CONDITIONS,
                             "test_conditions": TEST_CONDITIONS, "device_weights": DEVICE_WEIGHTS}

    # ---- Generative SLM baseline (zero-shot), both input styles ----
    genslm = GenerativeSLMBaseline()
    genslm_m2 = genslm.evaluate(m2_test, "model2style")
    genslm_m3 = genslm.evaluate(m3_test, "model3style")
    all_results["baseline_genslm_model2style"] = genslm_m2["metrics"]
    all_results["baseline_genslm_model3style"] = genslm_m3["metrics"]
    all_results["baseline_genslm_model2style"]["qos"] = genslm.benchmark_qos(m2_test, "model2style")
    all_results["baseline_genslm_model3style"]["qos"] = genslm.benchmark_qos(m3_test, "model3style")
    genslm.free()

    # ---- Per-tier accuracy (density_tier extracted from telemetry_text) ----
    all_results["model2"]["per_tier_accuracy"] = per_tier_accuracy(all_results["model2"]["predictions_path"])
    all_results["model3"]["per_tier_accuracy"] = per_tier_accuracy(all_results["model3"]["predictions_path"])

    # ---- QoS: bf16 and int4+compiled, both cross-encoders ----
    for variant, test_p, max_len in [
        ("model2", m2_test, Config.MODEL2_MAX_LEN),
        ("model3", m3_test, Config.MODEL3_MAX_LEN),
    ]:
        model_path = all_results[variant]["model_path"]
        all_results[variant]["qos_bf16"] = benchmark_qos(model_path, test_p, max_len, variant, quantized=False)
        all_results[variant]["qos_int4_compiled"] = benchmark_qos(model_path, test_p, max_len, variant, quantized=True)

    # ---- Pairwise comparisons: GenSLM vs Model2, GenSLM vs Model3, Model2 vs Model3 ----
    all_results["comparison_genslm_vs_model2"] = paired_comparison(
        genslm_m2["predictions_path"], all_results["model2"]["predictions_path"], "genslm", "model2"
    )
    all_results["comparison_genslm_vs_model3"] = paired_comparison(
        genslm_m3["predictions_path"], all_results["model3"]["predictions_path"], "genslm", "model3"
    )
    all_results["comparison_model2_vs_model3"] = paired_comparison(
        all_results["model2"]["predictions_path"], all_results["model3"]["predictions_path"], "model2", "model3"
    )

    with open(f"{RESULTS_DIR}/model2_model3_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"All results written to {RESULTS_DIR}/model2_model3_results.json")

    make_plots(all_results)


# --------------------------------------------------------------------------
# 10. FIGURES
# --------------------------------------------------------------------------
def make_plots(all_results: Dict[str, Any]):
    # Confusion matrices
    for variant in ["model2", "model3"]:
        cm = np.array(all_results[variant]["confusion_matrix"])
        plt.figure(figsize=(4.5, 4))
        plt.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
        plt.xticks([0, 1], ["Mismatch", "Match"])
        plt.yticks([0, 1], ["Mismatch", "Match"])
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(f"{variant.capitalize()} Confusion Matrix (seed={Config.CANONICAL_SEED})")
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/{variant}_confusion_matrix.png", dpi=300)
        plt.close()

    # Four-system accuracy/F1 comparison: GenSLM(T) < Model2, GenSLM(T+N) < Model3
    systems = ["GenSLM\n(telemetry)", "Model 2", "GenSLM\n(telemetry+neighbor)", "Model 3"]
    acc = [
        all_results["baseline_genslm_model2style"]["accuracy"],
        all_results["model2"]["accuracy_mean"],
        all_results["baseline_genslm_model3style"]["accuracy"],
        all_results["model3"]["accuracy_mean"],
    ]
    f1s = [
        all_results["baseline_genslm_model2style"]["f1"],
        all_results["model2"]["f1_mean"],
        all_results["baseline_genslm_model3style"]["f1"],
        all_results["model3"]["f1_mean"],
    ]
    x = np.arange(len(systems))
    width = 0.35
    plt.figure(figsize=(8, 5.5))
    plt.bar(x - width / 2, acc, width, label="Accuracy", color="#4c72b0")
    plt.bar(x + width / 2, f1s, width, label="F1", color="#dd8452")
    plt.xticks(x, systems, fontsize=9)
    plt.ylabel("Score")
    plt.title("Generative Baseline vs. Trained Cross-Encoders")
    plt.legend()
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/genslm_vs_crossencoders.png", dpi=300)
    plt.close()

    # QoS latency CDF, cross-encoders only (GenSLM excluded — different timing class)
    plt.figure(figsize=(7, 5))
    colors = {"model2_bf16": "#4c72b0", "model2_int4_compiled": "#8ab6f9",
              "model3_bf16": "#dd8452", "model3_int4_compiled": "#f5b78e"}
    for variant in ["model2", "model3"]:
        raw_path = f"{RESULTS_DIR}/{variant}_qos_raw.csv"
        if not os.path.exists(raw_path):
            continue
        raw = pd.read_csv(raw_path)
        for config in raw["config"].unique():
            lats = np.sort(raw[raw["config"] == config]["latency_ms"].values)
            cdf = np.arange(1, len(lats) + 1) / len(lats)
            plt.plot(lats, cdf * 100, label=config, color=colors.get(config), linewidth=2)
    plt.xlabel("Inference Latency (ms)")
    plt.ylabel("Cumulative Probability (%)")
    plt.title("Model 2 / Model 3 QoS: bf16 vs. int4+compiled\n(single forward pass; excludes generative SLM baseline)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model2_model3_qos_cdf.png", dpi=300)
    plt.close()

    # Per-condition results: genuine (C1, C2), swapped (C5) and forged (C3, C4) telemetry
    systems = {
        "GenSLM (T)": all_results["baseline_genslm_model2style"],
        "Model 2": {k[:-5]: v for k, v in all_results["model2"].items() if k.endswith("_mean")},
        "GenSLM (T+N)": all_results["baseline_genslm_model3style"],
        "Model 3": {k[:-5]: v for k, v in all_results["model3"].items() if k.endswith("_mean")},
        "Count rule": all_results["baseline_count_rule"],
        "Tier rule": all_results["baseline_tier_rule"],
    }
    bars = [("C1_accuracy", "C1 correct+genuine (acc)"), ("C2_accuracy", "C2 wrong+genuine (acc)"),
            ("C5_accuracy", "C5 correct+swapped (acc)"), ("C3_accuracy", "C3 correct+forged (acc)"),
            ("C4_pred_match_rate", "C4 wrong+forged (match rate)")]
    x = np.arange(len(systems))
    width = 0.16
    plt.figure(figsize=(10, 5.5))
    for i, (key, label) in enumerate(bars):
        vals = [m.get(key, np.nan) for m in systems.values()]
        plt.bar(x + (i - (len(bars) - 1) / 2) * width, vals, width, label=label)
    plt.xticks(x, list(systems.keys()), fontsize=9)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Per-condition results: genuine vs swapped vs forged telemetry")
    plt.legend(fontsize=8)
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/per_condition_results.png", dpi=300)
    plt.close()

    # Per-tier accuracy
    for variant in ["model2", "model3"]:
        tier_acc = all_results[variant].get("per_tier_accuracy")
        if not tier_acc:
            continue
        tiers = sorted(tier_acc.keys())
        accs = [tier_acc[t] for t in tiers]
        plt.figure(figsize=(6, 4))
        plt.bar(tiers, accs, color="#55a868")
        plt.xlabel("Device Density Tier (extracted from telemetry_text)")
        plt.ylabel("Accuracy")
        plt.title(f"{variant.capitalize()}: Accuracy by Density Tier")
        plt.xticks(rotation=20)
        plt.grid(True, axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/{variant}_tier_accuracy.png", dpi=300)
        plt.close()

    logger.info(f"Figures written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()