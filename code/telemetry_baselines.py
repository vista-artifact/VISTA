"""
telemetry_baselines.py

Full-system baselines that verify a drone's report without its image, on
exactly the test pairs of coobserver_experiment.py (C1 genuine, C2 wrong
description, C3 forged telemetry = L1, C5 swapped telemetry, C6 = L2), so
they compare one to one with VISTA's Model 2 and Model 3-L2.

    B1  telemetry plausibility (data-centric misbehaviour detection): the
        report is checked against what genuine reports look like.
          B1_iforest   Isolation Forest on genuine train telemetry
                       (unsupervised), threshold at a 5% false-alarm rate on
                       genuine val reports. Forged telemetry exists only in
                       the test split, so no supervised forgery detector can
                       be trained.
    B2  neighbour consistency (cooperative misbehaviour detection): the
        report is checked against the co-observers' own telemetry.
          B2_tier_k{k}     accept when the neighbour's reported tier is
                           within k tiers of the drone's reported tier
          B2_count         accept when |log((n_own+1)/(n_nb+1))| <= tau
          B2_vote_k{k}     majority over all co-observers, tier within k
        The neighbour is the same drone whose description Model 3 gets
        (lowest-numbered other UAV of the scene, as build_scene_splits.py);
        its genuine telemetry comes from the split before clean_splits.py.
        k / tau are chosen on val (balanced accuracy over C1 and C5, the
        conditions val has); B2_count is also reported at the B1 operating
        point (B2_count_fa5: 5% false alarms on genuine val reports), and its
        score -|log gap| gives ROC AUCs.

Neither baseline sees a description, so C2 gets the same input as C1 and is
not applicable; the L1 summary uses C1, C3 (supra) and C5. C6 telemetry is
C5's, so for a telemetry-only check L2 is exactly as hard as a swap.

Output (results_telemetry_baselines/):
    telemetry_baselines_results.json   every variant, VISTA rows for reference
    telemetry_baselines_predictions.csv

Usage (CPU only; VISTA rows need results_coobserver/coobserver_test_predictions.csv):
    python telemetry_baselines.py
"""
import os

os.environ.setdefault("USE_TF", "0")

import json
import logging
import re
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import Model2Model3BaselinesComparisions as S2
import coobserver_experiment as CO
import vista_account as va

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("TelemetryBaselines")

OUT_DIR = "./results_telemetry_baselines"
VISTA_PREDICTIONS = os.environ.get("VISTA_COOBSERVER_PREDICTIONS",
                                   "./results_coobserver/coobserver_test_predictions.csv")
VISTA_DESIGNS = {"self_only": "VISTA Model 2", "joint_model3_l2": "VISTA Model 3-L2"}
B2_TOLERANCES = [0, 1, 2]
B2_COUNT_TAUS = np.round(np.arange(0.1, 3.01, 0.1), 2)
SEED = 42
GROUPS = ["Real_2_UAVs", "Sim_3_UAVs", "Sim_5_UAVs"]

TELEMETRY_PATTERN = re.compile(
    r"at (?P<alt>[\d.]+) m reports (?P<tier>\w+) density.*?Link state is .*?, (?P<loss>[\d.]+)% loss, "
    r"(?P<deliv>[\d.]+) of (?P<offer>[\d.]+) kbps", re.I | re.S)
EMERGENCY_LOSS = {"no": 0, "minimal": 1, "moderate": 2, "severe": 3, "high": 3}


# --------------------------------------------------------------------------
# Features and neighbours
# --------------------------------------------------------------------------
def features(telemetry: str, group: str) -> list:
    m = TELEMETRY_PATTERN.search(str(telemetry))
    alt, loss, deliv, offer = (float(m[k]) for k in ("alt", "loss", "deliv", "offer")) if m else (np.nan,) * 4
    tier = va.TIER_NAMES.index(S2.density_tier(telemetry)) if S2.density_tier(telemetry) in va.TIER_NAMES else np.nan
    n = S2.reported_devices(telemetry)
    emergency = "emergency-vehicle transmission detected" in str(telemetry).lower()
    em = re.search(r"(\w+) packet loss on the emergency channel", str(telemetry), re.I)
    return [alt, tier, np.log1p(n), float(emergency),
            EMERGENCY_LOSS.get(em[1].lower(), np.nan) if em else -1.0,
            loss, np.log1p(deliv), np.log1p(offer), deliv / offer if offer else np.nan,
            np.log1p(offer) - np.log1p(n)] + [float(group == g) for g in GROUPS]


def feature_matrix(telemetry, groups) -> np.ndarray:
    return np.array([features(t, g) for t, g in zip(telemetry, groups)], dtype=float)


def uav_number(path: pd.Series) -> pd.Series:
    return path.str.extract(r"UAV(\d+)(?!.*UAV\d)", flags=re.I)[0].astype(int)


def coobserver_telemetry(split_csv: str) -> dict:
    """image_path -> genuine telemetry of each other UAV of its scene, the
    first one being the neighbour Model 3 sees (full_pipeline_test.neighbour_paths:
    lowest-numbered other UAV, undegraded image first)."""
    before = split_csv.replace(".csv", "_before_clean.csv")
    full = pd.read_csv(before if os.path.exists(before) else split_csv)
    full["image_path"] = full["image_path"].str.replace("\\", "/", regex=False)
    full["uav"] = uav_number(full["image_path"])
    full["degraded"] = full["image_path"].str.contains(r"-(?:loss|noise)\.", case=False)
    full = full.sort_values(["scene_key", "uav", "degraded", "image_path"])
    out = {}
    for _, scene in full.groupby("scene_key", sort=False):
        for path, uav in zip(scene["image_path"], scene["uav"]):
            others = scene[(scene["uav"] != uav) & scene["telemetry_text"].notna()].drop_duplicates("uav")
            out[path] = others["telemetry_text"].tolist()
    return out


def load(split_csv: str) -> pd.DataFrame:
    """coobserver_experiment pairs plus the co-observers' telemetry."""
    pairs = CO.build_pairs(CO.load(split_csv), CO.CONDITIONS)
    co = coobserver_telemetry(split_csv)
    paths = pairs["image_path"].str.replace("\\", "/", regex=False)
    pairs["coobserver_telemetry"] = paths.map(co).apply(lambda v: v if isinstance(v, list) else [])
    pairs["neighbour_telemetry"] = pairs["coobserver_telemetry"].apply(lambda v: v[0] if v else "")
    return pairs


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def scored_mask(pairs: pd.DataFrame) -> np.ndarray:
    """L1 summary pairs: C1, C3 supra-resolution, C5."""
    cond = pairs["condition"].values
    sub = (cond == "C3") & (pairs["telemetry_tier"] == pairs["genuine_tier"]).values
    return np.isin(cond, ["C1", "C3", "C5"]) & ~sub


def l1_metrics(pairs: pd.DataFrame, pred) -> dict:
    """Accuracy pooled over C1 + C3 supra + C5, and their mean (balanced)."""
    m = scored_mask(pairs)
    correct = np.asarray(pred).astype(int) == pairs["label"].values
    cond = pairs["condition"].values
    per = [correct[m & (cond == c)].mean() for c in ("C1", "C3", "C5") if (m & (cond == c)).any()]
    return {"l1_accuracy": float(correct[m].mean()), "l1_balanced_accuracy": float(np.mean(per)),
            "l1_n": int(m.sum())}


def all_metrics(pairs: pd.DataFrame, pred, prob=None) -> dict:
    out = CO.metrics(pairs, pred, prob)
    out.update(l1_metrics(pairs, pred))
    out["l3_evasion"] = CO.l3_evasion(out["C6_accuracy"])
    return out


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def tier_distance_to(pairs: pd.DataFrame, col: str) -> np.ndarray:
    return np.array([va.tier_distance(S2.density_tier(t), S2.density_tier(n)) if n else 0
                     for t, n in zip(pairs["telemetry"], pairs[col])])


def b2_tier(k):
    return lambda p: (tier_distance_to(p, "neighbour_telemetry") <= k).astype(int)


def count_gap(p: pd.DataFrame) -> np.ndarray:
    """|log((n_own+1)/(n_nb+1))|; 0 (consistent) without a neighbour."""
    own = p["telemetry"].map(S2.reported_devices).values
    nb = p["neighbour_telemetry"].map(lambda t: S2.reported_devices(t) if t else np.nan).values
    return np.nan_to_num(np.abs(np.log1p(own) - np.log1p(nb)), nan=0.0)


def b2_count(tau):
    return lambda p: (count_gap(p) <= tau).astype(int)


def b2_vote(k):
    def rule(p):
        out = []
        for t, others in zip(p["telemetry"], p["coobserver_telemetry"]):
            if not others:
                out.append(1)
                continue
            agree = [va.tier_distance(S2.density_tier(t), S2.density_tier(o)) <= k for o in others]
            out.append(int(np.mean(agree) >= 0.5))
        return np.array(out)
    return rule


FALSE_ALARM = 0.05


def false_alarm_threshold(score_genuine_val: np.ndarray) -> float:
    """Accept when score >= threshold; FALSE_ALARM of genuine val reports fall below."""
    return float(np.quantile(score_genuine_val, FALSE_ALARM))


def timed(fn, x, repeats: int = 5) -> float:
    """Mean ms per report of fn on the batch x."""
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(x)
    return (time.perf_counter() - t0) * 1000 / repeats / len(x)


# --------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train, val, test = (load(p) for p in (S2.Config.TRAIN_CSV, S2.Config.VAL_CSV, S2.Config.TEST_CSV))
    honest = test[test["condition"] == "C1"]
    has_nb = honest["neighbour_telemetry"] != ""
    nb_dist = tier_distance_to(honest[has_nb], "neighbour_telemetry")
    results = {"n_test_pairs": test["condition"].value_counts().sort_index().to_dict(),
               "neighbour_telemetry_available": float(has_nb.mean()),
               "neighbour_telemetry_tier_agreement_honest": {f"within{k}": float((nb_dist <= k).mean())
                                                             for k in B2_TOLERANCES},
               "baselines": {}}
    preds = test[["image_path", "group", "condition", "label", "telemetry_tier", "genuine_tier"]].copy()

    def record(name, pred, prob=None, extra=None):
        preds[name] = np.asarray(pred).astype(int)
        results["baselines"][name] = {**(extra or {}), "metrics": all_metrics(test, pred, prob)}

    # ---- B1: telemetry plausibility ----
    genuine_train = train[train["condition"] == "C1"].drop_duplicates("telemetry")
    x_train = feature_matrix(genuine_train["telemetry"], genuine_train["group"])
    x_val, x_test = (feature_matrix(p["telemetry"], p["group"]) for p in (val, test))
    fill = np.nanmedian(x_train, axis=0)
    x_train, x_val, x_test = (np.where(np.isnan(x), fill, x) for x in (x_train, x_val, x_test))
    iforest = IsolationForest(n_estimators=300, random_state=SEED).fit(x_train)
    genuine_val = (val["condition"] == "C1").values
    th = false_alarm_threshold(iforest.score_samples(x_val)[genuine_val])
    s_test = iforest.score_samples(x_test)
    record("B1_iforest", s_test >= th, s_test,
           {"threshold": th, "false_alarm_target": FALSE_ALARM, "n_train_reports": int(len(x_train)),
            "ms_per_report": timed(iforest.score_samples, x_test)})

    # ---- B2: neighbour consistency (thresholds chosen on val) ----
    candidates = {**{f"B2_tier_k{k}": b2_tier(k) for k in B2_TOLERANCES},
                  **{f"B2_count_tau{t}": b2_count(t) for t in B2_COUNT_TAUS},
                  **{f"B2_vote_k{k}": b2_vote(k) for k in B2_TOLERANCES}}
    val_scores = {c: l1_metrics(val, f(val))["l1_balanced_accuracy"] for c, f in candidates.items()}
    for family in ("B2_tier", "B2_count", "B2_vote"):
        members = [c for c in candidates if c.startswith(family)]
        best = max(members, key=val_scores.get)
        record(family, candidates[best](test), extra={"selected": best, "val_l1_balanced": val_scores[best]})
    best = max(("B2_tier", "B2_count", "B2_vote"), key=lambda f: results["baselines"][f]["val_l1_balanced"])
    results["B2_selected"] = best
    results["b2_val_grid"] = val_scores
    th = false_alarm_threshold(-count_gap(val[val["condition"] == "C1"]))
    gap = count_gap(test)
    record("B2_count_fa5", -gap >= th, -gap, {"tau": -th, "false_alarm_target": FALSE_ALARM})

    # ---- VISTA on the same pairs (canonical seed, reference descriptions) ----
    if os.path.exists(VISTA_PREDICTIONS):
        vista = pd.read_csv(VISTA_PREDICTIONS)
        assert len(vista) == len(test) and (vista["condition"].values == test["condition"].values).all() and \
            (vista["image_path"].values == test["image_path"].values).all()
        results["vista"] = {}
        for col, name in VISTA_DESIGNS.items():
            results["vista"][name] = all_metrics(test, vista[col].values, vista[f"{col}_prob"].values)
            preds[name] = vista[col].values
            results.setdefault("mcnemar_vs_vista", {})[name] = {
                b: CO.mcnemar(test, vista[col].values, preds[b].values) for b in results["baselines"]}
    else:
        logger.warning(f"{VISTA_PREDICTIONS} not found: VISTA rows skipped")

    preds.to_csv(f"{OUT_DIR}/telemetry_baselines_predictions.csv", index=False)
    with open(f"{OUT_DIR}/telemetry_baselines_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    rows = {**{n: r["metrics"] for n, r in results["baselines"].items()}, **results.get("vista", {})}
    for n, m in rows.items():
        logger.info(f"{n:18s} L1 acc {m['l1_accuracy']:.3f}  L1 bal {m['l1_balanced_accuracy']:.3f} | "
                    f"C1 {m['C1_accuracy']:.3f}  C3supra {m['C3_supra_accuracy']:.3f}  C5 {m['C5_accuracy']:.3f}"
                    f" | L2 (C6) {m['C6_accuracy']:.3f} | L3 k1 r5 {m['l3_evasion']['kappa1']['r5']:.3f}")
    logger.info(f"All results written to {OUT_DIR}/telemetry_baselines_results.json")


if __name__ == "__main__":
    main()
