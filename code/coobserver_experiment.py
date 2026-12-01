"""
Co-observer experiment: does the neighbour's account stop forgeries that
the drone's own account cannot?

The current Stage 2 test conditions are all Level L1 (forged telemetry, own
image intact), where the self account alone exposes the forgery. This script
adds the Level L2 attack of the threat model (evidence forger: telemetry AND
image replaced) and compares the verification designs on L1, L2 and L3.

Test conditions (test split, reference descriptions):
    C1  own description + genuine telemetry                          label 1
    C2  wrong description + genuine telemetry                        label 0
    C3  own description + forged telemetry (L1)                      label 0
    C5  own description + another image's telemetry                  label 0
    C6  L2: another image's description + that image's telemetry    label 0
        (the replaced image is described consistently with the forged
        telemetry, as stale footage would be; the co-observer is honest)
C6 uses exactly the donor of C5 (same split, subset, other scene, other
density tier), so every C6 forgery is supra-resolution.

Designs:
    self_only        Model 2 on the own account (a_s only)
    rule_tol{k}      paper decision rule, D = a_s AND a_p, with a_p = 1 when
                     the co-observer description's tier is within k tiers of
                     the telemetry tier (k = 0 exact, 1, 2)
    peer_verifier    paper decision rule with a learned a_p: a cross-encoder
                     on (co-observer description, telemetry), trained on
                     honest pairs vs swapped telemetry only (never on L2)
    joint_model3     the existing joint Model 3 (own + telemetry + neighbour),
                     trained without L2 examples
    joint_model3_l2  joint Model 3 retrained with C6 as an extra negative
Every test row has a co-observer, so Pending never occurs.

L3 (colluders) follows analytically from the L2 detection rate d: with
kappa colluders among |O| co-observers, one interval evades with
kappa/|O| + (1 - kappa/|O|)(1 - d), and r intervals with that to the power r.

Trained models (peer verifier, joint Model 3 L2) run over Config.SEEDS;
Model 2 and the existing Model 3 are the saved canonical-seed models.

Output (results_coobserver/):
    coobserver_results.json         every design: metrics per seed, mean/std
    coobserver_test_predictions.csv canonical-seed prediction of every design
Models: saved_peer_verifier/seed42, saved_cross_encoder_model3_l2/seed42.

Usage (needs saved_cross_encoder_model2_tier and _model3_tier):
    python coobserver_experiment.py
"""
import os


import gc
import json
import logging
import shutil

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

import Model2Model3BaselinesComparisions as S2
import vista_account as va

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("CoObserver")

OUT_DIR = "./results_coobserver"
PEER_DIR = "./saved_peer_verifier"
MODEL3_L2_DIR = "./saved_cross_encoder_model3_l2"
MODEL2_PATH = f"{S2.Config.MODEL2_OUTPUT_DIR}/seed{S2.Config.CANONICAL_SEED}"
MODEL3_PATH = f"{S2.Config.MODEL3_OUTPUT_DIR}/seed{S2.Config.CANONICAL_SEED}"
PEER_MAX_LEN = S2.Config.MODEL2_MAX_LEN
RULE_TOLERANCES = [0, 1, 2]
L3_COOBSERVERS = 3
L3_MAX_INTERVALS = 5
CONDITIONS = ["C1", "C2", "C3", "C5", "C6"]
DEVICE = S2.Config.DEVICE

assert S2.Config.HINT == "tier"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def l2_donors(df: pd.DataFrame) -> np.ndarray:
    """Row index of each row's C5 donor (-1: none). Replays the donor draw of
    S2.add_swapped_telemetry (same seed and order), then checks that the
    donor's telemetry is the C5 telemetry."""
    rng = np.random.default_rng(S2.Config.SWAP_SEED)
    groups, scenes = df["group"].values, df["scene_key"].values
    tiers = df["telemetry_text"].map(S2.density_tier).values
    donor = []
    for group, scene, tier in zip(groups, scenes, tiers):
        donors = np.flatnonzero((groups == group) & (scenes != scene) & (tiers != tier))
        donor.append(int(rng.choice(donors)) if len(donors) else -1)
    donor = np.array(donor)
    has = donor >= 0
    assert (df["telemetry_text"].values[donor[has]] == df["telemetry_text_swapped"].values[has]).all()
    return donor


def add_l2_description(df: pd.DataFrame) -> None:
    """description_l2: description of the C5 donor image."""
    donor = l2_donors(df)
    df["description_l2"] = np.where(donor >= 0, df["description_correct"].values[np.maximum(donor, 0)], "")


def load(path: str) -> pd.DataFrame:
    df = S2.load_split(path)
    add_l2_description(df)
    df["neighbour"] = df["next_drone_scene_description"]
    df["neighbour_tier"] = [va.description_tier(d, g) for d, g in zip(df["neighbour"], df["group"])]
    return df


# condition -> (own description column, telemetry column, label)
SOURCES = {
    "C1": ("description_correct", "telemetry_text", 1),
    "C2": ("description_wrong", "telemetry_text", 0),
    "C3": ("description_correct", "telemetry_text_wrong", 0),
    "C5": ("description_correct", "telemetry_text_swapped", 0),
    "C6": ("description_l2", "telemetry_text_swapped", 0),
}


def build_pairs(df: pd.DataFrame, conditions) -> pd.DataFrame:
    """One row per (image, condition) with the inputs of every design."""
    parts = []
    for cond in conditions:
        desc_col, tel_col, label = SOURCES[cond]
        sub = df[(df[desc_col] != "") & (df[tel_col] != "")]
        own_tier = [va.description_tier(d, g) for d, g in zip(sub[desc_col], sub["group"])]
        parts.append(pd.DataFrame({
            "own_text": [va.with_tier_hint(d, t) for d, t in zip(sub[desc_col], own_tier)],
            "telemetry": sub[tel_col].values,
            "neighbour_text": [va.with_tier_hint(d, t) for d, t in zip(sub["neighbour"], sub["neighbour_tier"])],
            "model3_text_b": ("Telemetry: " + sub[tel_col] + " | Next UAV State: " + sub["neighbour"]).values,
            "own_tier": own_tier,
            "telemetry_tier": sub[tel_col].map(S2.density_tier).values,
            "genuine_tier": sub["telemetry_text"].map(S2.density_tier).values,
            "neighbour_tier": sub["neighbour_tier"].values,
            "label": label, "condition": cond,
            "image_path": sub["image_path"].values, "group": sub["group"].values,
        }))
    return pd.concat(parts, ignore_index=True)


def as_training(pairs: pd.DataFrame, text_a: str, text_b: str) -> pd.DataFrame:
    return pairs.assign(text_a=pairs[text_a], text_b=pairs[text_b])[["text_a", "text_b", "label"]]


def peer_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Peer verifier training data: co-observer description against the
    genuine telemetry (match) or against swapped telemetry (mismatch)."""
    pairs = build_pairs(df, ["C1", "C5"])
    return as_training(pairs, "neighbour_text", "telemetry").sample(frac=1, random_state=S2.Config.PAIR_SEED)


def model3_l2_pairs(df: pd.DataFrame) -> pd.DataFrame:
    pairs = build_pairs(df, ["C1", "C2", "C5", "C6"])
    return S2.balance_positives(as_training(pairs, "own_text", "model3_text_b"))


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def train(name: str, seed: int, train_pairs: pd.DataFrame, val_pairs: pd.DataFrame, max_len: int):
    """Same recipe as S2.train_and_eval (fp32 weights, bf16 maths, 3 epochs,
    best epoch by val F1). Returns the trained model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(S2.Config.MODEL_NAME)

    def dataset(df):
        enc = tokenizer(df["text_a"].tolist(), df["text_b"].tolist(), truncation=True, max_length=max_len)
        return S2.PairDataset(enc, df["label"].tolist())

    model = AutoModelForSequenceClassification.from_pretrained(
        S2.Config.MODEL_NAME, num_labels=2, dtype=torch.float32, attn_implementation="eager")
    tmp_dir = f"./tmp_train_{name}_seed{seed}"
    args = TrainingArguments(
        output_dir=tmp_dir, num_train_epochs=3, per_device_train_batch_size=32, per_device_eval_batch_size=32,
        learning_rate=2e-5, weight_decay=0.01, bf16=torch.cuda.is_available(), tf32=torch.cuda.is_available(),
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="f1",
        logging_steps=10, report_to="none", remove_unused_columns=False, seed=seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset(train_pairs), eval_dataset=dataset(val_pairs),
                      data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                      compute_metrics=S2.compute_metrics_fn)
    logger.info(f"=== Training {name}, seed={seed}, {len(train_pairs)} pairs ===")
    trainer.train()
    model = trainer.model
    del trainer
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return model, tokenizer


def load_model(path: str):
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE)
    return model, AutoTokenizer.from_pretrained(path)


def save(model, tokenizer, path: str) -> None:
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


@torch.no_grad()
def predict(model, tokenizer, text_a, text_b, max_len: int, batch: int = 64) -> np.ndarray:
    """Match probability per pair."""
    model.eval().to(DEVICE)
    text_a, text_b, probs = list(text_a), list(text_b), []
    for i in range(0, len(text_a), batch):
        enc = tokenizer(text_a[i:i + batch], text_b[i:i + batch], truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt").to(DEVICE)
        probs.append(torch.softmax(model(**enc).logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def free(*models) -> None:
    for m in models:
        m.to("cpu")
    del models
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def metrics(pairs: pd.DataFrame, pred: np.ndarray, prob: np.ndarray = None) -> dict:
    """Per-condition accuracy (C3 also on supra-resolution forgeries only,
    C6 also by tier distance), balanced accuracy over genuine (C1), L1
    supra (C3) and L2 (C6), accuracy over all scored pairs, and ROC AUC of
    genuine vs each attack."""
    pred = np.asarray(pred).astype(int)
    correct = pred == pairs["label"].values
    cond = pairs["condition"].values
    supra = ~((cond == "C3") & (pairs["telemetry_tier"] == pairs["genuine_tier"])).values
    out = {}
    for c in CONDITIONS:
        m = cond == c
        if m.any():
            out[f"{c}_accuracy"], out[f"{c}_n"] = float(correct[m].mean()), int(m.sum())
    m3 = (cond == "C3") & supra
    out["C3_supra_accuracy"], out["C3_supra_n"] = float(correct[m3].mean()), int(m3.sum())
    c6 = cond == "C6"
    forged_dist = np.array([va.tier_distance(a, b) for a, b in zip(pairs["telemetry_tier"], pairs["genuine_tier"])])
    peer_dist = np.array([va.tier_distance(a, b) for a, b in zip(pairs["telemetry_tier"], pairs["neighbour_tier"])])
    for name, dist in (("forged_vs_genuine", forged_dist), ("forged_vs_coobserver", peer_dist)):
        for lo, hi, label in ((0, 0, "0"), (1, 1, "1"), (2, 9, "2plus")):
            m = c6 & (dist >= lo) & (dist <= hi)
            if m.any():
                out[f"C6_accuracy_{name}_dist{label}"] = float(correct[m].mean())
                out[f"C6_n_{name}_dist{label}"] = int(m.sum())
    out["balanced_accuracy"] = float(np.mean([out["C1_accuracy"], out["C3_supra_accuracy"], out["C6_accuracy"]]))
    out["accuracy_all_scored"] = float(correct[supra].mean())
    out["n_scored"] = int(supra.sum())
    if prob is not None:
        for attack, m_attack in (("C3_supra", m3), ("C5", cond == "C5"), ("C6", c6)):
            view = (cond == "C1") | m_attack
            out[f"C1_vs_{attack}_roc_auc"] = float(roc_auc_score(pairs["label"].values[view], prob[view]))
    for g in sorted(pairs["group"].unique()):
        for c in ("C1", "C6"):
            m = (cond == c) & (pairs["group"].values == g)
            out[f"{c}_accuracy_{g}"] = float(correct[m].mean())
    return out


def mcnemar(pairs: pd.DataFrame, pred_a, pred_b) -> dict:
    """Exact McNemar test on the scored pairs (C1, C2, C3 supra, C5, C6)."""
    cond = pairs["condition"].values
    scored = ~((cond == "C3") & (pairs["telemetry_tier"] == pairs["genuine_tier"])).values
    y = pairs["label"].values[scored]
    a, b = np.asarray(pred_a)[scored] == y, np.asarray(pred_b)[scored] == y
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": float(p)}


def l3_evasion(detection: float) -> dict:
    """Evasion probability of an L3 forgery sustained over r intervals, per
    number of colluders kappa among L3_COOBSERVERS co-observers."""
    out = {}
    for kappa in range(L3_COOBSERVERS):
        q = kappa / L3_COOBSERVERS
        per_interval = q + (1 - q) * (1 - detection)
        out[f"kappa{kappa}"] = {f"r{r}": float(per_interval ** r) for r in range(1, L3_MAX_INTERVALS + 1)}
    return out


def summarise(per_seed: list) -> dict:
    keys = [k for k in per_seed[0] if isinstance(per_seed[0][k], float)]
    return {k: {"mean": float(np.mean([s[k] for s in per_seed])), "std": float(np.std([s[k] for s in per_seed]))}
            for k in keys}


# --------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train_df, val_df, test_df = (load(p) for p in (S2.Config.TRAIN_CSV, S2.Config.VAL_CSV, S2.Config.TEST_CSV))
    test = build_pairs(test_df, CONDITIONS)
    logger.info(f"Test pairs per condition: {test['condition'].value_counts().sort_index().to_dict()}")
    honest = test[test["condition"] == "C1"]
    peer_agreement = {f"within{k}": float(np.mean([va.tier_distance(a, b) <= k for a, b in
                                                   zip(honest["neighbour_tier"], honest["telemetry_tier"])]))
                      for k in RULE_TOLERANCES}
    logger.info(f"Co-observer description tier vs genuine telemetry tier: {peer_agreement}")

    preds = test[["image_path", "group", "condition", "label", "own_tier", "telemetry_tier",
                  "genuine_tier", "neighbour_tier"]].copy()
    results = {"n_test_pairs": {c: int((test["condition"] == c).sum()) for c in CONDITIONS},
               "coobserver_tier_agreement_honest": peer_agreement, "designs": {}}

    # ---- Self account: Model 2 (saved canonical model) ----
    m2, tok2 = load_model(MODEL2_PATH)
    p_self = predict(m2, tok2, test["own_text"], test["telemetry"], S2.Config.MODEL2_MAX_LEN)
    free(m2)
    a_self = (p_self >= 0.5).astype(int)
    preds["self_only_prob"], preds["self_only"] = p_self, a_self
    results["designs"]["self_only"] = {"seeds": [S2.Config.CANONICAL_SEED], "metrics": metrics(test, a_self, p_self)}

    # ---- Paper rule, tier tolerance on the co-observer account ----
    peer_dist = np.array([va.tier_distance(a, b) for a, b in zip(test["neighbour_tier"], test["telemetry_tier"])])
    for k in RULE_TOLERANCES:
        pred = a_self & (peer_dist <= k)
        preds[f"rule_tol{k}"] = pred
        results["designs"][f"rule_tol{k}"] = {"seeds": [S2.Config.CANONICAL_SEED], "metrics": metrics(test, pred)}

    # ---- Paper rule, learned peer verifier; joint Model 3 retrained with L2 ----
    trained = {
        "peer_verifier": (peer_pairs, PEER_MAX_LEN, PEER_DIR, "neighbour_text", "telemetry"),
        "joint_model3_l2": (model3_l2_pairs, S2.Config.MODEL3_MAX_LEN, MODEL3_L2_DIR, "own_text", "model3_text_b"),
    }
    for name, (builder, max_len, save_dir, col_a, col_b) in trained.items():
        train_pairs, val_pairs = builder(train_df), builder(val_df)
        per_seed = []
        for seed in S2.Config.SEEDS:
            model, tok = train(name, seed, train_pairs, val_pairs, max_len)
            prob = predict(model, tok, test[col_a], test[col_b], max_len)
            if name == "peer_verifier":
                peer_pred = (prob >= 0.5).astype(int)
                pred, design_prob = a_self & peer_pred, np.minimum(p_self, prob)
            else:
                pred, design_prob = (prob >= 0.5).astype(int), prob
            per_seed.append(metrics(test, pred, design_prob))
            if seed == S2.Config.CANONICAL_SEED:
                save(model, tok, f"{save_dir}/seed{seed}")
                preds[f"{name}_prob"], preds[name] = design_prob, pred
                if name == "peer_verifier":
                    preds["peer_account"] = peer_pred
                    results["peer_account_alone"] = metrics(test, peer_pred, prob)
            free(model)
        results["designs"][name] = {"seeds": S2.Config.SEEDS, "metrics_per_seed": per_seed,
                                    "metrics": per_seed[S2.Config.SEEDS.index(S2.Config.CANONICAL_SEED)],
                                    "mean_std": summarise(per_seed),
                                    "n_train_pairs": int(len(train_pairs))}

    # ---- Existing joint Model 3 (trained without L2) ----
    m3, tok3 = load_model(MODEL3_PATH)
    p3 = predict(m3, tok3, test["own_text"], test["model3_text_b"], S2.Config.MODEL3_MAX_LEN)
    free(m3)
    preds["joint_model3_prob"], preds["joint_model3"] = p3, (p3 >= 0.5).astype(int)
    results["designs"]["joint_model3"] = {"seeds": [S2.Config.CANONICAL_SEED],
                                          "metrics": metrics(test, preds["joint_model3"].values, p3)}

    # ---- Comparisons and L3 ----
    designs = [d for d in results["designs"] if d != "self_only"]
    results["mcnemar_vs_self_only"] = {d: mcnemar(test, preds["self_only"], preds[d]) for d in designs}
    results["l3_evasion"] = {d: l3_evasion(results["designs"][d]["metrics"]["C6_accuracy"])
                             for d in results["designs"]}
    results["config"] = {"model2": MODEL2_PATH, "model3": MODEL3_PATH, "rule_tolerances": RULE_TOLERANCES,
                         "l3_coobservers": L3_COOBSERVERS, "seeds": S2.Config.SEEDS, "hint": S2.Config.HINT}

    preds.to_csv(f"{OUT_DIR}/coobserver_test_predictions.csv", index=False)
    with open(f"{OUT_DIR}/coobserver_results.json", "w") as f:
        json.dump(results, f, indent=2)
    for d, r in results["designs"].items():
        m = r["metrics"]
        logger.info(f"{d:16s} C1 {m['C1_accuracy']:.3f}  C2 {m['C2_accuracy']:.3f}  C3supra {m['C3_supra_accuracy']:.3f}"
                    f"  C5 {m['C5_accuracy']:.3f}  C6(L2) {m['C6_accuracy']:.3f}  balanced {m['balanced_accuracy']:.3f}"
                    f"  all {m['accuracy_all_scored']:.3f}")
    logger.info(f"All results written to {OUT_DIR}/coobserver_results.json")


if __name__ == "__main__":
    main()
