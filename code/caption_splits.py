"""
caption_splits.py

Captions every image of the train / val / test splits (before clean_splits.py,
so every neighbour is included) with the deployed pipeline: density
classifier (seed 42) -> captioner prefilled with "DENSITY: <tier>." (tier
source "forced" of full_pipeline_test.py). caption_stage2.py trains and
tests Stage 2 on these captions.

Sharded for a SLURM array: shard i of n takes every n-th image.

Output: captions_cache/shard{i}of{n}.csv
    image_path, group, classifier_tier, raw_caption, description

Usage:
    VISTA_SHARD=0 VISTA_N_SHARDS=4 python caption_splits.py
"""
import os

os.environ.setdefault("VISTA_ACCOUNT", "tier")
os.environ.setdefault("VISTA_TIER_SOURCE", "forced")

import logging

import pandas as pd
from PIL import Image
from tqdm import tqdm

import density_classifier as DC
import full_pipeline_test as F
import Model2Model3BaselinesComparisions as S2

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("CaptionSplits")

CACHE_DIR = "./captions_cache"
SHARD = int(os.environ.get("VISTA_SHARD", 0))
N_SHARDS = int(os.environ.get("VISTA_N_SHARDS", 1))

assert F.TIER_SOURCE == "forced"


def split_images() -> pd.DataFrame:
    frames = []
    for csv in (S2.Config.TRAIN_CSV, S2.Config.VAL_CSV, S2.Config.TEST_CSV):
        before = csv.replace(".csv", "_before_clean.csv")
        frames.append(pd.read_csv(before if os.path.exists(before) else csv)[["image_path", "group"]])
    images = pd.concat(frames)
    images["image_path"] = images["image_path"].str.replace("\\", "/", regex=False)
    return images.drop_duplicates("image_path").sort_values("image_path").reset_index(drop=True)


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    images = split_images().iloc[SHARD::N_SHARDS]
    logger.info(f"Shard {SHARD}/{N_SHARDS}: {len(images)} images")
    cap_model, processor = F.load_captioner()
    classifier = DC.load()
    rows = []
    for path, group in tqdm(zip(images["image_path"], images["group"]), total=len(images), desc="captioning"):
        image = Image.open(path).convert("RGB")
        tier = DC.predict_tier(*classifier, image, group)
        raw = F.caption(cap_model, processor, image, tier)
        _, _, description, _ = F.caption_account(raw, group, tier)
        rows.append({"image_path": path, "group": group, "classifier_tier": tier,
                     "raw_caption": raw, "description": description})
    out = f"{CACHE_DIR}/shard{SHARD}of{N_SHARDS}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"Wrote {out}")


if __name__ == "__main__":
    main()
