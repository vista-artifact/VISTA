"""
caption_stage2.py

Stage 2 trained on the deployed captions as well as the reference
descriptions. Model 3-L2 (coobserver_experiment.py) was trained with the
neighbour's reference description; in the deployed pipeline the neighbour's
account is its SmolVLM caption (short, often cut mid-sentence), and Model
3-L2 then rejects most honest drones. Here both verifiers see both kinds of
text in training:

    model2_mix      reference C1, C2, C5  +  caption C1, C5
    model3_l2_mix   reference C1, C2, C5, C6 (reference neighbour)
                    + caption C1, C5, C6 (caption own account, caption neighbour)
Positives are repeated to balance the classes; recipe, seeds and checkpoint
selection as in coobserver_experiment.train (best val F1, val built the same way).

Captions come from caption_splits.py (deployed pipeline: density classifier
seed 42, captioner prefilled with its tier). No wrong-description caption
exists, so caption pairs have no C2; caption pairs keep the reference names
(C1 genuine, C3 forged telemetry = L1, C5 swap, C6 = L2), and on the test
split they are the end-to-end pairs E1 / E3 / E5 / E6 of full_pipeline_test.py.

Every design is scored on both test sets:
    reference   coobserver_experiment pairs (reference descriptions)
    caption     end-to-end pairs (deployed captions, own and neighbour)
Designs: model2 and model3_l2 (existing, reference-trained) and the two
mixed models (Config seeds, mean / std).

Output (results_caption_stage2/):
    caption_stage2_results.json
    caption_stage2_test_predictions.csv   canonical seed, both test sets
Models: saved_cross_encoder_model2_mix/seed42, saved_cross_encoder_model3_l2_mix/seed42.

Usage (needs captions_cache/ from caption_splits.py):
    python caption_stage2.py
"""
import os


import glob
import json
import logging
import re

import numpy as np
import pandas as pd

import Model2Model3BaselinesComparisions as S2
import coobserver_experiment as CO
import telemetry_baselines as TB
import vista_account as va

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("CaptionStage2")

CACHE_DIR = "./captions_cache"
OUT_DIR = "./results_caption_stage2"
MODEL3_L2_PATH = f"{CO.MODEL3_L2_DIR}/seed{S2.Config.CANONICAL_SEED}"
MIX_DIRS = {"model2_mix": "./saved_cross_encoder_model2_mix",
            "model3_l2_mix": "./saved_cross_encoder_model3_l2_mix"}
# caption condition -> (own description, its tier, telemetry, label)
CAPTION_SOURCES = {
    "C1": ("caption", "caption_tier", "telemetry_text", 1),
    "C3": ("caption", "caption_tier", "telemetry_text_wrong", 0),
    "C5": ("caption", "caption_tier", "telemetry_text_swapped", 0),
    "C6": ("caption_l2", "caption_tier_l2", "telemetry_text_swapped", 0),
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_captions() -> pd.DataFrame:
    shards = sorted(glob.glob(f"{CACHE_DIR}/shard*of*.csv"))
    assert shards, f"no captions in {CACHE_DIR}: run caption_splits.py first"
    n = {int(re.search(r"of(\d+)", s)[1]) for s in shards}
    assert len(n) == 1 and len(shards) == n.pop(), f"incomplete caption shards: {shards}"
    caps = pd.concat([pd.read_csv(s) for s in shards])
    caps["description"] = caps["description"].fillna("")
    return caps.set_index("image_path")


def neighbour_image(split_csv: str) -> dict:
    """image_path -> neighbour image (full_pipeline_test.neighbour_paths: the
    lowest-numbered other UAV of the scene, undegraded image first)."""
    before = split_csv.replace(".csv", "_before_clean.csv")
    full = pd.read_csv(before if os.path.exists(before) else split_csv)
    full["image_path"] = full["image_path"].str.replace("\\", "/", regex=False)
    full["uav"] = TB.uav_number(full["image_path"])
    full["degraded"] = full["image_path"].str.contains(r"-(?:loss|noise)\.", case=False)
    full = full.sort_values(["scene_key", "uav", "degraded", "image_path"])
    out = {}
    for _, scene in full.groupby("scene_key", sort=False):
        for path, uav in zip(scene["image_path"], scene["uav"]):
            others = scene[scene["uav"] != uav]
            out[path] = others["image_path"].iloc[0] if len(others) else ""
    return out


def load(split_csv: str, caps: pd.DataFrame) -> pd.DataFrame:
    """coobserver_experiment split plus own / neighbour / L2-donor captions."""
    df = CO.load(split_csv)
    paths = df["image_path"].str.replace("\\", "/", regex=False)
    neighbours = paths.map(neighbour_image(split_csv)).fillna("")
    missing = (~paths.isin(caps.index)).sum() + (~neighbours.isin(caps.index)).sum()
    assert missing == 0, f"{split_csv}: {missing} images without a caption"
    df["caption"] = caps.loc[paths, "description"].values
    df["caption_tier"] = caps.loc[paths, "classifier_tier"].values
    df["neighbour_caption"] = caps.loc[neighbours, "description"].values
    df["neighbour_caption_tier"] = caps.loc[neighbours, "classifier_tier"].values
    donor = CO.l2_donors(df)
    for col in ("caption", "caption_tier"):
        df[f"{col}_l2"] = np.where(donor >= 0, df[col].values[np.maximum(donor, 0)], "")
    return df


def build_caption_pairs(df: pd.DataFrame, conditions) -> pd.DataFrame:
    """CO.build_pairs with the deployed captions as own and neighbour accounts."""
    parts = []
    for cond in conditions:
        desc_col, tier_col, tel_col, label = CAPTION_SOURCES[cond]
        sub = df[(df[desc_col] != "") & (df[tel_col] != "")]
        parts.append(pd.DataFrame({
            "own_text": [va.with_tier_hint(d, t) for d, t in zip(sub[desc_col], sub[tier_col])],
            "telemetry": sub[tel_col].values,
            "neighbour_text": [va.with_tier_hint(d, t) for d, t in
                               zip(sub["neighbour_caption"], sub["neighbour_caption_tier"])],
            "model3_text_b": ("Telemetry: " + sub[tel_col] + " | Next UAV State: " + sub["neighbour_caption"]).values,
            "own_tier": sub[tier_col].values,
            "telemetry_tier": sub[tel_col].map(S2.density_tier).values,
            "genuine_tier": sub["telemetry_text"].map(S2.density_tier).values,
            "neighbour_tier": sub["neighbour_caption_tier"].values,
            "label": label, "condition": cond,
            "image_path": sub["image_path"].values, "group": sub["group"].values,
        }))
    return pd.concat(parts, ignore_index=True)


def training_pairs(name: str, df: pd.DataFrame) -> pd.DataFrame:
    if name == "model2_mix":
        ref = CO.as_training(CO.build_pairs(df, ["C1", "C2", "C5"]), "own_text", "telemetry")
        cap = CO.as_training(build_caption_pairs(df, ["C1", "C5"]), "own_text", "telemetry")
    else:
        ref = CO.as_training(CO.build_pairs(df, ["C1", "C2", "C5", "C6"]), "own_text", "model3_text_b")
        cap = CO.as_training(build_caption_pairs(df, ["C1", "C5", "C6"]), "own_text", "model3_text_b")
    return S2.balance_positives(pd.concat([ref, cap], ignore_index=True))


# --------------------------------------------------------------------------
def evaluate(pairs: pd.DataFrame, pred, prob) -> dict:
    out = CO.metrics(pairs, pred, prob)
    out.update(TB.l1_metrics(pairs, pred))
    out["l3_evasion"] = CO.l3_evasion(out["C6_accuracy"])
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    caps = load_captions()
    train_df, val_df, test_df = (load(p, caps) for p in (S2.Config.TRAIN_CSV, S2.Config.VAL_CSV,
                                                         S2.Config.TEST_CSV))
    test_sets = {"reference": CO.build_pairs(test_df, CO.CONDITIONS),
                 "caption": build_caption_pairs(test_df, ["C1", "C3", "C5", "C6"])}
    for s, p in test_sets.items():
        logger.info(f"Test {s} pairs: {p['condition'].value_counts().sort_index().to_dict()}")
    inputs = {"model2": ("own_text", "telemetry", S2.Config.MODEL2_MAX_LEN),
              "model3_l2": ("own_text", "model3_text_b", S2.Config.MODEL3_MAX_LEN)}
    inputs["model2_mix"], inputs["model3_l2_mix"] = inputs["model2"], inputs["model3_l2"]
    results = {"n_test_pairs": {s: p["condition"].value_counts().sort_index().to_dict()
                                for s, p in test_sets.items()},
               "caption_tier_equals_genuine_test": float(
                   (test_df["caption_tier"] == test_df["telemetry_text"].map(S2.density_tier)).mean()),
               "designs": {}}
    preds = {s: p[["image_path", "group", "condition", "label"]].copy() for s, p in test_sets.items()}

    def score(model, tok, name):
        col_a, col_b, max_len = inputs[name]
        out = {}
        for s, p in test_sets.items():
            prob = CO.predict(model, tok, p[col_a], p[col_b], max_len)
            out[s] = (prob >= 0.5).astype(int), prob
        return out

    # ---- Existing reference-trained models ----
    for name, path in (("model2", CO.MODEL2_PATH), ("model3_l2", MODEL3_L2_PATH)):
        model, tok = CO.load_model(path)
        scored = score(model, tok, name)
        CO.free(model)
        results["designs"][name] = {"seeds": [S2.Config.CANONICAL_SEED], "path": path,
                                    "metrics": {s: evaluate(test_sets[s], *scored[s]) for s in test_sets}}
        for s, (pred, prob) in scored.items():
            preds[s][name], preds[s][f"{name}_prob"] = pred, prob

    # ---- Mixed reference + caption training ----
    for name, save_dir in MIX_DIRS.items():
        train_pairs, val_pairs = training_pairs(name, train_df), training_pairs(name, val_df)
        per_seed = {s: [] for s in test_sets}
        for seed in S2.Config.SEEDS:
            model, tok = CO.train(name, seed, train_pairs, val_pairs, inputs[name][2])
            scored = score(model, tok, name)
            for s in test_sets:
                per_seed[s].append(evaluate(test_sets[s], *scored[s]))
            if seed == S2.Config.CANONICAL_SEED:
                CO.save(model, tok, f"{save_dir}/seed{seed}")
                for s, (pred, prob) in scored.items():
                    preds[s][name], preds[s][f"{name}_prob"] = pred, prob
            CO.free(model)
        canonical = S2.Config.SEEDS.index(S2.Config.CANONICAL_SEED)
        results["designs"][name] = {"seeds": S2.Config.SEEDS, "n_train_pairs": int(len(train_pairs)),
                                    "metrics": {s: per_seed[s][canonical] for s in test_sets},
                                    "metrics_per_seed": per_seed,
                                    "mean_std": {s: CO.summarise(per_seed[s]) for s in test_sets}}

    results["mcnemar"] = {s: {f"{a}_vs_{b}": CO.mcnemar(test_sets[s], preds[s][a], preds[s][b])
                              for a, b in (("model2", "model2_mix"), ("model3_l2", "model3_l2_mix"),
                                           ("model2_mix", "model3_l2_mix"))}
                          for s in test_sets}
    pd.concat([p.assign(test_set=s) for s, p in preds.items()]).to_csv(
        f"{OUT_DIR}/caption_stage2_test_predictions.csv", index=False)
    with open(f"{OUT_DIR}/caption_stage2_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    for name, r in results["designs"].items():
        for s, m in r["metrics"].items():
            logger.info(f"{name:14s} {s:9s} C1 {m['C1_accuracy']:.3f}  C3supra {m['C3_supra_accuracy']:.3f}"
                        f"  C5 {m['C5_accuracy']:.3f}  L1 acc {m['l1_accuracy']:.3f}  L2 (C6) {m['C6_accuracy']:.3f}")
    logger.info(f"All results written to {OUT_DIR}/caption_stage2_results.json")


if __name__ == "__main__":
    main()
