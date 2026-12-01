"""
build_scene_splits.py

Builds ONE scene-level train / val / test split of AirCopBench, shared by
Stage 1 and Stage 2, with every Real scene that has forged ("wrong")
telemetry placed in the test split.

Why scene-level: images of the same scene are near-duplicates (the other
UAV's view of the same moment, or the -loss/-noise copy of the same
photo), and the peer check reads the co-observer's description. Every
image of a scene lands in the same split.

Scene keys:
  Real_2_UAVs : capture id,        e.g. R:23-00000001      (UAV1, UAV2, -loss, -noise)
  Sim_3_UAVs  : scene + frame,     e.g. S3:001:0042        (UAV1..UAV3)
  Sim_5_UAVs  : scene + timestamp, e.g. S5:3-40m:0001      (UAV1..UAV5)

Split rules:
  Real : the scenes in the forged-telemetry file -> test (all their images).
         The remaining Real scenes -> train / val. No other Real scene
         goes to test, so every Real test image has forged telemetry.
  Sim3, Sim5 : scenes shuffled with a fixed seed, 70 / 15 / 15.

Output (in --out-dir, default SceneSplit/):
  AirCop_Text_Telemetry_train.csv / _val.csv / _test.csv
      Same columns in all three: the original 8, plus other_uav_ids and
      next_drone_scene_description (for Model 3), plus
        group                 Real_2_UAVs / Sim_3_UAVs / Sim_5_UAVs
        scene_key             the grouping key above
        telemetry_text_wrong  forged telemetry text (Real test rows only;
                              empty elsewhere), made with the same
                              Text_Template.telemetry_to_text() as the
                              genuine telemetry_text.
      other_uav_descriptions is left out: no stage reads it and it is
      ~277 MB.
  split_manifest.csv   image_path, group, scene_key, split

Co-observer columns are computed per scene key: next_drone_scene_description
is the description of the lowest-numbered other UAV in the same scene
(undegraded image preferred), and other_uav_ids lists the other UAVs in
that scene. Empty when the scene has no other UAV image.

Usage:
    python dataset/build_scene_splits.py      # reads AirCop_Text_Telemetry.csv, writes SceneSplit/
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "Telemetry_to_Text"))
from Text_Template import telemetry_to_text  # noqa: E402

SPLITS = ("train", "val", "test")
KEEP_COLUMNS = [
    "image_path", "description_correct", "description_wrong", "event",
    "approximate_time", "telemetry_scene", "telemetry_uav_id", "telemetry_text",
    "other_uav_ids", "next_drone_scene_description",
]

SCENE_PATTERNS = [
    ("Real_2_UAVs", re.compile(r"(\d+-\d+)-UAV\d+(?:-loss|-noise)?\.", re.I),
     lambda m: f"R:{m.group(1)}"),
    ("Sim_3_UAVs", re.compile(r"scene_(\d+)[\\/]UAV\d+[\\/]UAV\d+_frame_(\d+)\.", re.I),
     lambda m: f"S3:{m.group(1)}:{m.group(2)}"),
    ("Sim_5_UAVs", re.compile(r"(\d+-\d+m)-(\d+)-UAV\d+\.", re.I),
     lambda m: f"S5:{m.group(1)}:{m.group(2)}"),
]


def scene_of(image_path):
    for group, pattern, key in SCENE_PATTERNS:
        if group in image_path:
            m = pattern.search(image_path)
            return group, (key(m) if m else None)
    return None, None


def recompute_neighbours(df):
    """other_uav_ids / next_drone_scene_description from the same scene key."""
    uav = df["image_path"].str.extract(r"UAV(\d+)(?!.*UAV\d)", flags=re.I)[0].astype(int)
    degraded = df["image_path"].str.contains(r"-(?:loss|noise)\.", case=False)
    images = (pd.DataFrame({"scene_key": df["scene_key"], "uav": uav, "degraded": degraded,
                            "path": df["image_path"], "desc": df["description_correct"]})
                .sort_values(["scene_key", "uav", "degraded", "path"]))
    by_scene = {k: g for k, g in images.groupby("scene_key", sort=False)}

    ids, first = [], []
    for key, own_uav in zip(df["scene_key"], uav):
        others = by_scene[key][by_scene[key]["uav"] != own_uav]
        ids.append(";".join(str(u) for u in others["uav"].unique()))
        first.append(others["desc"].iloc[0] if len(others) else "")
    df["other_uav_ids"] = ids
    df["next_drone_scene_description"] = first


def assign_scenes(scenes, rng, train_frac, val_frac):
    """Shuffle sorted scene keys and cut them train / val / test."""
    scenes = sorted(scenes)
    order = rng.permutation(len(scenes))
    n_train = round(train_frac * len(scenes))
    n_val = round(val_frac * len(scenes))
    split = {}
    for rank, i in enumerate(order):
        split[scenes[i]] = ("train" if rank < n_train
                            else "val" if rank < n_train + n_val else "test")
    return split


def forged_text_lookup(path):
    """(capture_id, uav_id) -> forged telemetry text."""
    tel = pd.read_csv(path)
    tel["capture_id"] = tel["scene"].astype(str).str.replace("\\", "/").str.rsplit("/", n=1).str[-1]
    tel["text"] = tel.apply(telemetry_to_text, axis=1)
    return {(c, str(int(u))): t for c, u, t in zip(tel["capture_id"], tel["uav_id"], tel["text"])}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-csv", default=HERE / "AirCop_Text_Telemetry.csv")
    p.add_argument("--wrong-telemetry-csv",
                   default=HERE / "GenerateWrongTelemetry" / "combined_real2uav_telemetry_wrong_test.csv")
    p.add_argument("--out-dir", default=HERE / "SceneSplit")
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.data_csv)
    for col in ("other_uav_ids", "next_drone_scene_description"):   # recomputed below
        df[col] = ""
    df = df[KEEP_COLUMNS].copy()
    scene = df["image_path"].map(scene_of)
    df["group"] = scene.str[0]
    df["scene_key"] = scene.str[1]
    bad = df[df["scene_key"].isna()]
    if len(bad):
        sys.exit(f"Could not derive a scene key for {len(bad)} images, e.g.:\n"
                 + bad["image_path"].head().to_string())
    recompute_neighbours(df)

    forged = forged_text_lookup(args.wrong_telemetry_csv)
    forged_scenes = {f"R:{c}" for c, _ in forged}

    # ---- assign every scene to a split --------------------------------
    rng = np.random.RandomState(args.seed)
    split_of = {}

    real_scenes = set(df.loc[df["group"] == "Real_2_UAVs", "scene_key"])
    missing = forged_scenes - real_scenes
    if missing:
        sys.exit(f"Forged scenes not found among Real images: {sorted(missing)}")
    split_of.update({s: "test" for s in forged_scenes})
    # Remaining Real scenes go to train / val only; val keeps its usual
    # share of ALL Real scenes, so train is not shrunk further.
    rest = real_scenes - forged_scenes
    val_share = args.val_frac * len(real_scenes) / len(rest)
    rest_split = assign_scenes(rest, rng, 1.0 - val_share, val_share)
    split_of.update({s: ("val" if v != "train" else "train") for s, v in rest_split.items()})

    for group in ("Sim_3_UAVs", "Sim_5_UAVs"):
        scenes = set(df.loc[df["group"] == group, "scene_key"])
        split_of.update(assign_scenes(scenes, rng, args.train_frac, args.val_frac))

    df["split"] = df["scene_key"].map(split_of)

    # ---- forged telemetry text on Real test rows -----------------------
    is_real_test = (df["group"] == "Real_2_UAVs") & (df["split"] == "test")
    keys = df.loc[is_real_test, "image_path"].str.extract(r"(\d+-\d+)-UAV(\d+)", flags=re.I)
    df["telemetry_text_wrong"] = ""
    df.loc[is_real_test, "telemetry_text_wrong"] = [
        forged.get((c, u), "") for c, u in zip(keys[0], keys[1])]
    no_forged = df[is_real_test & (df["telemetry_text_wrong"] == "")]
    if len(no_forged):
        sys.exit(f"{len(no_forged)} Real test images have no forged telemetry:\n"
                 + no_forged["image_path"].to_string())

    # ---- checks ---------------------------------------------------------
    leaked = df.groupby("scene_key")["split"].nunique()
    assert (leaked == 1).all(), f"Scenes in more than one split: {list(leaked[leaked > 1].index)}"
    assert not (df["telemetry_text_wrong"].ne("") & ~is_real_test).any()

    # ---- write ----------------------------------------------------------
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    columns = KEEP_COLUMNS + ["group", "scene_key", "telemetry_text_wrong"]
    for s in SPLITS:
        df.loc[df["split"] == s, columns].to_csv(out / f"AirCop_Text_Telemetry_{s}.csv", index=False)
    df[["image_path", "group", "scene_key", "split"]].to_csv(out / "split_manifest.csv", index=False)

    # ---- summary --------------------------------------------------------
    summary = (df.assign(has_telemetry=df["telemetry_text"].notna())
                 .groupby(["group", "split"])
                 .agg(scenes=("scene_key", "nunique"), images=("image_path", "size"),
                      with_telemetry=("has_telemetry", "sum"))
                 .unstack("split").fillna(0).astype(int))
    print(summary.to_string())
    print(f"\nTotal images: " + ", ".join(f"{s} {int((df['split'] == s).sum())}" for s in SPLITS))
    print(f"Real test images with forged telemetry: {int(is_real_test.sum())} "
          f"({len(forged_scenes)} scenes)")
    print(f"Images with no other UAV in their scene (empty neighbour): "
          f"{int((df['next_drone_scene_description'] == '').sum())}")
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
