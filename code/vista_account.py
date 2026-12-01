"""
vista_account.py

The visual account a drone's verification module states about its scene,
shared by Stage 1 (what SmolVLM is trained to write), Stage 2 (the hint
the cross-encoder compares with the telemetry) and the full pipeline.

Following the paper, verification works at the resolution of density
tiers, not exact counts: the account is the density tier of the scene,
written as the first line of the caption, e.g. "DENSITY: moderate."

The tier of a description is that of its expected device count: the
description is parsed by parse_scene_descriptions.py (the parser the
telemetry device counts came from) and weighted by the subset's device
model. The tier boundaries are those of the telemetry text
(Dataset/Telemetry_to_Text/Text_Template.py, _DEVICE_BINS), so a correct
account and the genuine telemetry name the same tier.

The emergency state is not part of the account on this dataset: the
emergency clause of the Real telemetry does not follow the scene (315 of
341 samples with an active emergency transmission describe no emergency
vehicle) and Sim telemetry has no emergency clause.
"""
import math
import re

import parse_scene_descriptions as psd

# Device model per subset: devices = people + houses*w + vehicles*w + emergency*w + baseline.
# Recovered from the data (exact share of genuine telemetry reproduced from
# description_correct): Real and Sim5 match 1/7/3/10 (96% / 100%), Sim3
# matches the parser defaults 1/7/1/3 (89%); the rest are variant /
# nearest-configuration matches made when the telemetry was built.
DEVICE_WEIGHTS = {
    "Real_2_UAVs": {"people": 1, "house": 7, "regular_vehicle": 3, "emergency_vehicle": 10},
    "Sim_3_UAVs": {"people": 1, "house": 7, "regular_vehicle": 1, "emergency_vehicle": 3},
    "Sim_5_UAVs": {"people": 1, "house": 7, "regular_vehicle": 3, "emergency_vehicle": 10},
}
DEVICE_BASELINE = 4

TIERS = [(0, 4, "minimal"), (5, 32, "low"), (33, 77, "moderate"), (78, 131, "high"), (132, math.inf, "extreme")]
TIER_NAMES = [name for _, _, name in TIERS]

ACCOUNT_PATTERN = re.compile(r"DENSITY:\s*(" + "|".join(TIER_NAMES) + r")\b\.?", re.IGNORECASE)


def devices_from_counts(counts: dict, group: str) -> int:
    return DEVICE_BASELINE + sum(w * counts[k] for k, w in DEVICE_WEIGHTS[group].items())


def expected_devices(description: str, group: str) -> int:
    return devices_from_counts(psd.extract_counts(str(description), "", []), group)


def tier_of(devices: int) -> str:
    return next(name for lo, hi, name in TIERS if lo <= devices <= hi)


def description_tier(description: str, group: str) -> str:
    return tier_of(expected_devices(description, group))


def tier_distance(a: str, b: str) -> int:
    return abs(TIER_NAMES.index(a) - TIER_NAMES.index(b))


def account_line(description: str, group: str) -> str:
    return f"DENSITY: {description_tier(description, group)}."


def split_account(text: str):
    """(tier, or None if the text has no account line; text without the account line)."""
    m = ACCOUNT_PATTERN.search(text)
    if not m:
        return None, text
    return m.group(1).lower(), (text[:m.start()] + text[m.end():]).strip()


def with_tier_hint(description: str, tier: str) -> str:
    """Hint goes first, so tokenizer truncation (which cuts the end) never removes it."""
    return f"Expected density from description: {tier}. {description}"


def tier_metrics(rows) -> dict:
    """rows: (predicted tier or None/NaN, reference tier, group). The same
    metrics for every tier estimator (captioner account line, classifier).
    A missing prediction counts as wrong."""
    import numpy as np
    import pandas as pd
    df = pd.DataFrame(rows, columns=["pred", "ref", "group"])
    df["pred"] = [p if isinstance(p, str) else None for p in df["pred"]]
    found = df["pred"].notna()
    correct = df["pred"] == df["ref"]
    within_one = [isinstance(p, str) and tier_distance(p, r) <= 1 for p, r in zip(df["pred"], df["ref"])]
    return {
        "account_line_found_rate": float(found.mean()),
        "tier_accuracy": float(correct.mean()),
        "tier_within_one_accuracy": float(np.mean(within_one)),
        # reference: always answering the most frequent tier of this test set
        "tier_majority_class_accuracy": float(df["ref"].value_counts(normalize=True).iloc[0]),
        "tier_macro_recall": float(np.mean([correct[df["ref"] == t].mean() for t in df["ref"].unique()])),
        "tier_accuracy_per_group": {g: float(correct[df["group"] == g].mean()) for g in sorted(df["group"].unique())},
        "tier_recall_per_tier": {t: float(correct[df["ref"] == t].mean()) for t in TIER_NAMES if (df["ref"] == t).any()},
        # rows: reference tier, columns: predicted tier ("none" = no prediction)
        "tier_confusion": pd.crosstab(df["ref"], df["pred"].fillna("none")).to_dict(orient="index"),
    }
