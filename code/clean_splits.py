"""
clean_splits.py

Removes images whose telemetry density tier comes from a parser error.

The device counts behind every telemetry sample were parsed from the
reference description by parse_scene_descriptions.py. That parser misses
some written counts:
  - an "and" between the number and the noun
        "15-20 high-rise and mid-rise buildings"  -> 0 buildings
  - number words                 "Two large office buildings" -> 0
  - a broken en dash in ranges   "15�20 buildings"
For those images the description, the telemetry and the Stage 2 labels
agree with each other but not with the image (e.g. a city of towers whose
telemetry reports minimal density).

Rule: re-parse each description with these three cases fixed and drop the
row if its density tier changes. The rule uses only the description text,
never model output, and is applied to train, val and test alike. A fixed
parser that over-counts can only drop extra rows, never create a label.

Run once from code/ (after setup/link_assets.sh):
    python clean_splits.py
Writes:
    AirCop_Text_Telemetry_{split}.csv               cleaned (used by every stage)
    AirCop_Text_Telemetry_{split}_before_clean.csv  original, kept as backup
    removed_parser_errors.csv                       every removed row, for review
"""
import os
import re

import pandas as pd

import parse_scene_descriptions as psd
from vista_account import devices_from_counts as devices, tier_of as tier

SPLITS = ["train", "val", "test"]

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
NUMBER_WORD_PATTERN = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)
QUANTITY_ALLOWING_AND = re.compile(psd.QUANTITY_NEAR_NOUN.pattern.replace(r"(?!and\b)", ""), re.IGNORECASE)


def fixed_counts(description: str) -> dict:
    text = description.replace("�", "-")
    text = NUMBER_WORD_PATTERN.sub(lambda m: str(NUMBER_WORDS[m.group(1).lower()]), text)
    original = psd.QUANTITY_NEAR_NOUN
    psd.QUANTITY_NEAR_NOUN = QUANTITY_ALLOWING_AND
    try:
        return psd.extract_counts(text, "", [])
    finally:
        psd.QUANTITY_NEAR_NOUN = original


def main():
    removed = []
    for split in SPLITS:
        path = f"AirCop_Text_Telemetry_{split}.csv"
        backup = f"AirCop_Text_Telemetry_{split}_before_clean.csv"
        if not os.path.exists(backup):
            os.replace(path, backup)
        df = pd.read_csv(backup)

        desc = df["description_correct"].fillna("").astype(str)
        old = [devices(psd.extract_counts(d, "", []), g) for d, g in zip(desc, df["group"])]
        new = [devices(fixed_counts(d), g) for d, g in zip(desc, df["group"])]
        drop = pd.Series([tier(o) != tier(n) for o, n in zip(old, new)], index=df.index)

        removed.append(df[drop].assign(
            split=split, devices_parsed=pd.Series(old, index=df.index)[drop],
            devices_fixed_parser=pd.Series(new, index=df.index)[drop],
            tier_parsed=[tier(o) for o, d in zip(old, drop) if d],
            tier_fixed_parser=[tier(n) for n, d in zip(new, drop) if d],
        )[["split", "group", "image_path", "devices_parsed", "devices_fixed_parser",
           "tier_parsed", "tier_fixed_parser", "description_correct"]])
        df[~drop].to_csv(path, index=False)

        forged = df.get("telemetry_text_wrong", pd.Series("", index=df.index)).fillna("").astype(str) != ""
        print(f"{split:5s}: {len(df)} -> {int((~drop).sum())} rows "
              f"(removed {int(drop.sum())}: {df[drop]['group'].value_counts().to_dict()}; "
              f"forged rows {int(forged.sum())} -> {int((forged & ~drop).sum())})")

    pd.concat(removed).to_csv("removed_parser_errors.csv", index=False)
    print("Removed rows listed in removed_parser_errors.csv")


if __name__ == "__main__":
    main()
