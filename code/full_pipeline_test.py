"""
full_pipeline_test.py

End-to-end test of the VISTA pipeline on the test split:

    image --(density estimator)--> tier
    image --(Stage 1: SmolVLM-256M + LoRA, bf16, adapter merged)--> account "DENSITY: <tier>." + description
    account + telemetry (+ co-observer account) --(Stage 2 cross-encoders)--> match / mismatch

Every description Stage 2 sees here is the account the captioner writes for the image (end-to-end
setting, conditions E*); the same images with their reference descriptions (reference setting, C*)
are scored by the same models in the same run, so the two can be compared pair by pair. The
account line is removed from the description, and its tier becomes the hint
"Expected density from description: <tier>." (vista_account.py).

Pairs per test image (same telemetry and swap donors as Stage 2; code names, see the README):
    E1  account + genuine telemetry                       label 1 (match)
    E5  account + swapped telemetry (another scene's)     label 0 (swap, paper C4/E4)
    E3  account + fabricated telemetry                    label 0 (Real-2 images)
    E6  the E5 donor's account + the donor's telemetry,
        honest co-observer account                        label 0 (evidence replay, paper C5/E5)
Fabricated telemetry is also reported on supra-resolution forgeries only (*_supra_*): a
sub-resolution forgery stays in the genuine tier, so no check at tier resolution separates it.

The peer check gets the co-observer's account: the captioner's account of the co-observer's view,
chosen as in build_scene_splits.py (from the test split before clean_splits.py, so the co-observer
is the same image Stage 2 used).

Tier source (VISTA_TIER_SOURCE), the Stage 1 design steps:
    caption     the captioner writes its own tier line (default)  -> results_full_pipeline_tier/
    classifier  the density estimator's tier replaces it           -> results_full_pipeline_tier_clf/
    forced      the estimator's "DENSITY: <tier>." line is prefilled and the captioner continues
                after it, so the description cannot contradict the tier (deployed)
                                                                   -> results_full_pipeline_tier_clfforced/

Timing and memory: captioner, density estimator and the timed Stage 2 model stay on the GPU
together, as deployed. Latency is the full chain for single images after warm-up, per stage
(load + estimator, captioner, verifier), for the self check and the peer check.

Output (results_full_pipeline_tier[_clf|_clfforced]/):
    captions.csv                    every test image's account and tiers
    full_pipeline_predictions.csv   every pair, every Stage 2 model
    full_pipeline_latency_raw.csv   per-image latency per stage
    full_pipeline_results.json      all metrics

Usage (needs the Stage 1 adapter, the density estimator and the Stage 2 models):
    VISTA_TIER_SOURCE=forced python full_pipeline_test.py
"""
import os

ACCOUNT = "tier"   # tier-first account "DENSITY: <tier>." (SmolVLM_withDataSplit.py)
TIER_SOURCE = os.environ.get("VISTA_TIER_SOURCE", "caption")
assert TIER_SOURCE in ("caption", "classifier", "forced"), TIER_SOURCE

import json
import logging
import re
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import Model2Model3BaselinesComparisions as S2
import SmolVLM_withDataSplit as S1
import density_classifier as DC
import vista_account as va

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("FullPipeline")

CAPTION_TOKENS = S1.Config.MAX_NEW_TOKENS
OUT_DIR = "./results_full_pipeline_tier" + {"caption": "", "classifier": "_clf", "forced": "_clfforced"}[TIER_SOURCE]
ADAPTER_PATH = f"{S1.Config.OUTPUT_DIR}/adapter_final"
NEIGHBOUR_SOURCE_CSV = "AirCop_Text_Telemetry_test_before_clean.csv"  # falls back to the test split
STAGE2_MODELS = {
    "model2": (f"{S2.Config.MODEL2_OUTPUT_DIR}/seed{S2.Config.CANONICAL_SEED}", S2.Config.MODEL2_MAX_LEN, S2.model2_text_b),
    "model3": (f"{S2.Config.MODEL3_OUTPUT_DIR}/seed{S2.Config.CANONICAL_SEED}", S2.Config.MODEL3_MAX_LEN, S2.model3_text_b),
}
# L2 pairs (E6 / C6) and Model 3 retrained with L2 negatives (coobserver_experiment.py)
import coobserver_experiment as CO  # noqa: E402
if os.path.isdir(f"{CO.MODEL3_L2_DIR}/seed{S2.Config.CANONICAL_SEED}"):
    STAGE2_MODELS["model3_l2"] = (f"{CO.MODEL3_L2_DIR}/seed{S2.Config.CANONICAL_SEED}",
                                  S2.Config.MODEL3_MAX_LEN, S2.model3_text_b)
LATENCY_WARMUP = 5
LATENCY_TRIALS = 50
STAGE2_BATCH = 32
DEVICE = "cuda"


# --------------------------------------------------------------------------
# Stage 1: deployed captioner
# --------------------------------------------------------------------------
def load_captioner():
    """Setup C: bf16 base + LoRA adapter, merged into the base weights."""
    model, processor = S1.load_base("bf16")
    model = S1.attach_adapter(model, ADAPTER_PATH).merge_and_unload()
    model.eval()
    return model, processor


_PREFILL_MARK = "\x00PREFILL\x00"


def forced_prompt(processor, tier: str) -> str:
    """Chat prompt whose answer already starts with the tier line, rendered
    exactly as in training (the template's text up to the description)."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": S1.Config.PROMPT}]},
                {"role": "assistant", "content": [{"type": "text", "text": f"DENSITY: {tier}.\n{_PREFILL_MARK}"}]}]
    full = processor.apply_chat_template(messages, add_generation_prompt=False)
    return full[:full.index(_PREFILL_MARK)]


@torch.no_grad()
def caption(model, processor, image: Image.Image, forced_tier: str = None) -> str:
    """Same prompt and decoding as Stage 1's evaluation. With forced_tier the
    answer is prefilled with that tier line, the generation budget is reduced
    by its length, and the returned caption includes it."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": S1.Config.PROMPT}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    budget, prefix = CAPTION_TOKENS, ""
    if forced_tier is not None:
        plain_len = len(processor.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        prompt = forced_prompt(processor, forced_tier)
        budget -= len(processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]) - plain_len
        prefix = f"DENSITY: {forced_tier}.\n"
    inputs = processor(text=prompt, images=[[image]], return_tensors="pt").to(DEVICE)
    out = model.generate(**inputs, max_new_tokens=budget)
    return prefix + processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def caption_account(text: str, group: str, classifier_tier: str = None):
    """(expected devices or None, expected tier, description without the account line, account
    line found). A tier line gives no device count; a caption without one falls back to parsing
    its free text, as for the reference. classifier_tier (estimator) replaces the caption's tier."""
    account, description = S1.split_account(text)
    if classifier_tier is not None:
        return None, classifier_tier, description, account is not None
    if account is None:
        devices = S2.expected_devices(description, group)
        return devices, va.tier_of(devices), description, False
    return None, account, description, True


def hint(description: str, devices, tier: str) -> str:
    return va.with_tier_hint(description, tier)


def neighbour_paths(df: pd.DataFrame) -> pd.Series:
    """Neighbour image per row, chosen as in build_scene_splits.py: the
    lowest-numbered other UAV of the same scene, undegraded image first."""
    uav = df["image_path"].str.extract(r"UAV(\d+)(?!.*UAV\d)", flags=re.I)[0].astype(int)
    degraded = df["image_path"].str.contains(r"-(?:loss|noise)\.", case=False)
    images = (pd.DataFrame({"scene_key": df["scene_key"], "uav": uav, "degraded": degraded,
                            "path": df["image_path"]})
                .sort_values(["scene_key", "uav", "degraded", "path"]))
    by_scene = {k: g for k, g in images.groupby("scene_key", sort=False)}
    out = []
    for key, own in zip(df["scene_key"], uav):
        others = by_scene[key][by_scene[key]["uav"] != own]
        out.append(others["path"].iloc[0] if len(others) else "")
    return pd.Series(out, index=df.index)


# --------------------------------------------------------------------------
# Pairs
# --------------------------------------------------------------------------
def build_pipeline_pairs(test: pd.DataFrame, text_b_builder) -> pd.DataFrame:
    """E1/E5/E3 (and E6 = L2) from captions, plus C1/C5/C3 (C6) from reference
    descriptions, for the same images, telemetry and swap donors. In *6 the
    own account is the C5 donor's (its caption / reference description) and
    the telemetry is the donor's genuine telemetry; the neighbour is honest."""
    parts = []
    for source, desc_col, exp_col, tier_col, prefix in [
        ("caption", "caption", "expected_devices_caption", "expected_tier_caption", "E"),
        ("reference", "description_correct", "expected_devices_correct", "expected_tier_reference", "C"),
    ]:
        for cond, tel_col, label in [("1", "telemetry_text", 1), ("5", "telemetry_text_swapped", 0),
                                     ("3", "telemetry_text_wrong", 0), ("6", "telemetry_text_swapped", 0)]:
            if cond == "6":
                desc_col, exp_col, tier_col = (f"{c}_l2" for c in (desc_col, exp_col, tier_col))
            sub = test if tel_col == "telemetry_text" else test[test[tel_col] != ""]
            sub = sub[sub[desc_col] != ""]
            parts.append(pd.DataFrame({
                "text_a": [hint(d, n, t) for d, n, t in zip(sub[desc_col], sub[exp_col], sub[tier_col])],
                "text_b": text_b_builder(sub, tel_col).values,
                "expected_devices": sub[exp_col].values,
                "expected_tier": sub[tier_col].values,
                "reported_devices": sub[tel_col].map(S2.reported_devices).values,
                "density_tier": sub[tel_col].map(S2.density_tier).values,
                "genuine_tier": sub["telemetry_text"].map(S2.density_tier).values,
                "label": label, "condition": prefix + cond, "source": source,
                "image_path": sub["image_path"].values, "group": sub["group"].values,
            }))
    return pd.concat(parts, ignore_index=True)


@torch.no_grad()
def stage2_predict(model, tokenizer, pairs: pd.DataFrame, max_len: int) -> np.ndarray:
    probs = []
    for i in range(0, len(pairs), STAGE2_BATCH):
        b = pairs.iloc[i:i + STAGE2_BATCH]
        enc = tokenizer(b["text_a"].tolist(), b["text_b"].tolist(), truncation=True,
                        max_length=max_len, padding=True, return_tensors="pt").to(DEVICE)
        probs.append(torch.softmax(model(**enc).logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def view_metrics(pred: pd.DataFrame, genuine: str, attack: str, name: str) -> dict:
    """Genuine-vs-attack detection on the same descriptions, using Stage 2's
    metric code (pairs relabelled C1 / C5 so the attack is read as such)."""
    view = pred[pred["condition"].isin([genuine, attack])].copy()
    if view["condition"].nunique() < 2:
        return {}
    view["condition"] = view["condition"].map({genuine: "C1", attack: "C5"})
    m = S2.condition_metrics(view.drop(columns="genuine_tier"))
    return {f"{name}_accuracy": m["telemetry_swap_accuracy"],
            f"{name}_mismatch_recall": m["telemetry_swap_mismatch_recall"],
            f"{name}_roc_auc": m.get("telemetry_swap_roc_auc", float("nan"))}


def summarise(pred: pd.DataFrame) -> dict:
    """Per-condition accuracy (E* caption pairs, C* reference pairs), per-subset
    genuine accuracy, and genuine-vs-attack views (forged views: Real only;
    *_supra: supra-resolution forgeries only)."""
    out = {}
    for cond, s in pred.groupby("condition"):
        out[f"{cond}_accuracy"] = float((s["pred_label"] == s["true_label"]).mean())
        out[f"{cond}_n"] = int(len(s))
    sub_resolution = pred["condition"].str.endswith("3") & (pred["density_tier"] == pred["genuine_tier"])
    supra = pred[~sub_resolution]
    for cond, s in supra[supra["condition"].str.endswith("3")].groupby("condition"):
        out[f"{cond}_supra_accuracy"] = float((s["pred_label"] == s["true_label"]).mean())
        out[f"{cond}_supra_n"] = int(len(s))
    real, real_supra = (p[p["group"] == "Real_2_UAVs"] for p in (pred, supra))
    for g, attack, subset, suffix in [("E1", "E5", pred, ""), ("E1", "E3", real, ""), ("E1", "E3", real_supra, "_supra"),
                                      ("C1", "C5", pred, ""), ("C1", "C3", real, ""), ("C1", "C3", real_supra, "_supra"),
                                      ("E1", "E6", pred, ""), ("C1", "C6", pred, "")]:
        out.update(view_metrics(subset, g, attack, f"{g}_vs_{attack}{suffix}"))
    for (cond, g), s in pred[pred["condition"].isin(["E1", "C1"])].groupby(["condition", "group"]):
        out[f"{cond}_accuracy_{g}"] = float((s["pred_label"] == 1).mean())
    return out


def tier_rule(pred: pd.DataFrame) -> pd.Series:
    return (pred["expected_tier"] == pred["density_tier"]).astype(int)


# --------------------------------------------------------------------------
# Timing: the whole chain for one image
# --------------------------------------------------------------------------
@torch.no_grad()
def time_pipeline(cap_model, processor, model, tokenizer, max_len, rows: pd.DataFrame, classifier=None,
                  with_neighbour=False):
    """Per-image latency of the whole chain and of each stage (ms). With
    with_neighbour the verifier is Model 3: the neighbour's caption is
    received, not computed here (the neighbour drone writes it itself)."""
    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    def one(row):
        t0 = sync()
        image = Image.open(row["image_path"]).convert("RGB")
        clf_tier = DC.predict_tier(*classifier, image, row["group"]) if classifier else None
        t1 = sync()
        raw = caption(cap_model, processor, image, clf_tier if TIER_SOURCE == "forced" else None)
        devices, tier, text, _ = caption_account(raw, row["group"], clf_tier)
        t2 = sync()
        text_b = (f"Telemetry: {row['telemetry_text']} | Next UAV State: {row['next_drone_scene_description']}"
                  if with_neighbour else row["telemetry_text"])
        enc = tokenizer(hint(text, devices, tier), text_b, truncation=True, max_length=max_len,
                        return_tensors="pt").to(DEVICE)
        model(**enc)
        t3 = sync()
        return [(t3 - t0) * 1000, (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000]

    for _, row in rows.head(LATENCY_WARMUP).iterrows():
        one(row)
    torch.cuda.reset_peak_memory_stats()
    lats = pd.DataFrame([one(row) for _, row in rows.iterrows()],
                        columns=["latency_ms", "load_and_classifier_ms", "captioner_ms", "verifier_ms"])
    return lats, torch.cuda.max_memory_allocated() / 1024 ** 2


def latency_summary(lats: pd.DataFrame, peak_mb: float, weights_mb: dict) -> dict:
    out = {"mean_latency_ms": float(lats["latency_ms"].mean()),
           "p50_latency_ms": float(lats["latency_ms"].median()),
           "p95_latency_ms": float(np.percentile(lats["latency_ms"], 95)), "n_trials": int(len(lats)),
           "mean_stage_ms": {c: float(lats[c].mean()) for c in lats.columns if c != "latency_ms"},
           "peak_gpu_memory_mb_all_models_loaded": float(peak_mb),
           "weights_gpu_memory_mb": {k: float(v) for k, v in weights_mb.items()},
           "gpu": torch.cuda.get_device_name(0)}
    return out


# --------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    full = pd.read_csv(NEIGHBOUR_SOURCE_CSV if os.path.exists(NEIGHBOUR_SOURCE_CSV) else S2.Config.TEST_CSV)
    full["image_path"] = full["image_path"].str.replace("\\", "/", regex=False)

    # ---- Stage 1: caption every test image (neighbours included) ----
    cap_model, processor = load_captioner()
    weights_mb = {"stage1_captioner": torch.cuda.memory_allocated() / 1024 ** 2}

    # ---- Density classifier first: its tier feeds the captioner when forced ----
    classifier, clf_tiers = None, {}
    if TIER_SOURCE != "caption":
        before = torch.cuda.memory_allocated()
        classifier = DC.load()
        weights_mb["density_classifier"] = (torch.cuda.memory_allocated() - before) / 1024 ** 2
        for path, group in tqdm(zip(full["image_path"], full["group"]), total=len(full), desc="density classifier"):
            if path not in clf_tiers:
                clf_tiers[path] = DC.predict_tier(*classifier, Image.open(path).convert("RGB"), group)

    captions = {}
    for path in tqdm(full["image_path"], desc="captioning"):
        if path not in captions:
            captions[path] = caption(cap_model, processor, Image.open(path).convert("RGB"),
                                     clf_tiers[path] if TIER_SOURCE == "forced" else None)

    # ---- Stage 2 inputs: same rows, swaps and expected counts as Stage 2 ----
    test = S2.load_split(S2.Config.TEST_CSV)
    test["image_path"] = test["image_path"].str.replace("\\", "/", regex=False)
    descriptions = {p: S1.split_account(c)[1] for p, c in captions.items()}
    test["raw_caption"] = test["image_path"].map(captions).fillna("")
    test["classifier_tier"] = test["image_path"].map(clf_tiers) if classifier else None
    parsed = [caption_account(c, g, t) for c, g, t in zip(test["raw_caption"], test["group"], test["classifier_tier"])]
    test["expected_devices_caption"] = [p[0] for p in parsed]
    test["expected_tier_caption"] = [p[1] for p in parsed]
    test["caption"] = [p[2] for p in parsed]
    test["account_line_found"] = [p[3] for p in parsed]
    test["expected_tier_reference"] = test["expected_devices_correct"].map(va.tier_of)
    test["genuine_tier"] = test["telemetry_text"].map(S2.density_tier)
    neighbour = neighbour_paths(full).set_axis(full["image_path"])
    test["next_drone_scene_description"] = test["image_path"].map(neighbour).map(descriptions).fillna("")
    donor = CO.l2_donors(test)   # the C5 donor's account, for E6 / C6
    for col in ("caption", "expected_devices_caption", "expected_tier_caption",
                "description_correct", "expected_devices_correct", "expected_tier_reference"):
        test[f"{col}_l2"] = np.where(donor >= 0, test[col].values[np.maximum(donor, 0)],
                                     "" if test[col].dtype == object else np.nan)

    pd.DataFrame({"image_path": test["image_path"], "group": test["group"], "caption": test["raw_caption"],
                  "account_line_found": test["account_line_found"],
                  "expected_tier_caption": test["expected_tier_caption"],
                  "expected_tier_reference": test["expected_tier_reference"],
                  "genuine_telemetry_tier": test["genuine_tier"],
                  "expected_devices_caption": test["expected_devices_caption"],
                  "expected_devices_reference": test["expected_devices_correct"],
                  "reported_devices_genuine": test["telemetry_text"].map(S2.reported_devices)}
                 ).to_csv(f"{OUT_DIR}/captions.csv", index=False)
    same_tier = test["expected_tier_caption"] == test["expected_tier_reference"]
    logger.info(f"Caption tier == reference tier for {same_tier.mean():.1%} of {len(test)} images")

    # ---- Stage 2 on caption and reference pairs ----
    results = {"n_test_images": int(len(test)), "caption_max_new_tokens": CAPTION_TOKENS,
               "account": ACCOUNT, "tier_source": TIER_SOURCE,
               "classifier_variant": ({"variant": "seed42", "seeds": [42], "tta": False}
                                      if TIER_SOURCE != "caption" else None),
               "stage2_hint": S2.Config.HINT, "stage2_models": S2.Config.MODEL2_OUTPUT_DIR,
               "adapter": ADAPTER_PATH,
               "account_line_found_rate": float(test["account_line_found"].mean()),
               "caption_tier_equals_reference_tier": float(same_tier.mean()),
               "caption_tier_equals_genuine_telemetry_tier": float(
                   (test["expected_tier_caption"] == test["genuine_tier"]).mean()),
               "caption_tier_within_one_of_genuine": float(np.mean(
                   [va.tier_distance(a, b) <= 1 for a, b in zip(test["expected_tier_caption"], test["genuine_tier"])])),
               "caption_tier_accuracy_per_group": {g: float(s.mean()) for g, s in
                                                   (test["expected_tier_caption"] == test["genuine_tier"]).groupby(test["group"])},
               # rows: genuine telemetry tier, columns: tier from the caption
               "caption_tier_confusion": pd.crosstab(test["genuine_tier"], test["expected_tier_caption"]).to_dict(orient="index"),
               "caption_ends_mid_sentence": float((~test["caption"].str.strip().str.endswith((".", "!", "?"))).mean()),
               "caption_mean_words": float(test["caption"].str.split().str.len().mean())}
    all_preds = []
    stage2 = {}
    for name, (path, max_len, builder) in STAGE2_MODELS.items():
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.bfloat16).to(DEVICE).eval()
        stage2[name] = (model, tok, max_len)
        pairs = build_pipeline_pairs(test, builder)
        prob = stage2_predict(model, tok, pairs, max_len)
        pred = pairs.assign(model=name, true_label=pairs["label"], pred_prob_match=prob,
                            pred_label=(prob >= 0.5).astype(int))
        results[name] = summarise(pred)
        if "tier_rule" not in results:
            results["tier_rule"] = summarise(pred.assign(pred_label=tier_rule(pred)).drop(columns="pred_prob_match"))
        all_preds.append(pred)
        logger.info(f"{name}: {results[name]}")
    weights_mb["stage2_models"] = (torch.cuda.memory_allocated() / 1024 ** 2 - weights_mb["stage1_captioner"]
                                   - weights_mb.get("density_classifier", 0.0))
    pd.concat(all_preds).to_csv(f"{OUT_DIR}/full_pipeline_predictions.csv", index=False)

    # ---- End-to-end timing and memory: deployed = captioner (+ classifier) + one verifier ----
    del model, tok   # the loop variables still pointed at the last Model 3
    rng = np.random.default_rng(42)
    rows = test.iloc[rng.choice(len(test), size=min(LATENCY_TRIALS, len(test)), replace=False)]
    raw = []
    for verifier in ["model2", "model3_l2"]:
        if verifier not in stage2:
            continue
        for name, (m, _, _) in stage2.items():   # only the timed verifier stays on the GPU
            m.to(DEVICE if name == verifier else "cpu")
        torch.cuda.empty_cache()
        weights_mb["deployed_total"] = torch.cuda.memory_allocated() / 1024 ** 2
        model, tok, max_len = stage2[verifier]
        lats, peak_mb = time_pipeline(cap_model, processor, model, tok, max_len, rows, classifier,
                                      with_neighbour=verifier != "model2")
        raw.append(lats.assign(verifier=verifier))
        results[f"end_to_end_{verifier}"] = latency_summary(lats, peak_mb, weights_mb)
        logger.info(f"end to end, {verifier}: {results[f'end_to_end_{verifier}']}")
    pd.concat(raw).to_csv(f"{OUT_DIR}/full_pipeline_latency_raw.csv", index=False)

    with open(f"{OUT_DIR}/full_pipeline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"All results written to {OUT_DIR}/full_pipeline_results.json")


if __name__ == "__main__":
    main()
