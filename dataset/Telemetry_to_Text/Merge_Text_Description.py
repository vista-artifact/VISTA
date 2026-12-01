"""
Merge_Text_Description.py

Merges ImagesDescriptions/AirCop.csv (image list and descriptions) with the
three telemetry-text tables (real2_text.csv, Sim3_text.csv, Sim5_text.csv,
written next to this script by Text_Template.py) into one CSV.

USAGE
-----
    python dataset/Telemetry_to_Text/Merge_Text_Description.py

Writes, next to this script, AirCop_merged.csv (with the match columns
match_group / match_status / match_distance) and scene_device_counts.csv
(device counts parsed from the descriptions), and writes
dataset/AirCop_Text_Telemetry.csv (the merged table without the match
columns), the input of build_scene_splits.py.

MATCHING LOGIC PER GROUP
-------------------------
1. Real_2_UAVs (real2_text.csv)
   Exact key match. The image filename encodes a numeric capture id and
   UAV number, e.g. "23-00000001-UAV1.jpg" (also "-loss"/"-noise"
   variants of the same capture). real2_text.csv's "scene" column ends
   in the same numeric id, and "uav_id" matches the UAV number. This is
   a verified 1:1 key match, not an assumption.

2. Sim_3_UAVs (Sim3_text.csv) -- matched via reconstructed device counts
   Per the project's own pipeline (run_sim3_perframe.py + sim3_telemetry_
   capture.cc), ns-3 is run once per unique (scene_id, uav1_devices,
   uav2_devices, uav3_devices) configuration, and every frame sharing
   that configuration reuses the same telemetry row. Device counts come
   from parse_scene_descriptions.py applied to AirCop.csv's
   "description_correct" text (default weights: houses=7, regular
   vehicles=1, emergency vehicles=3, +4 invisible baseline per UAV).

   Running that exact script and rebuilding each frame's
   "scene_XXX_d<d1>-<d2>-<d3>" key and comparing to Sim3_text.csv gives
   an EXACT match for 68.2% of frames (349/512, scenes 001-006). The
   remainder get an exact match on 0 of them by chance -- this is a
   real derivation, not a guess -- but some device counts drift from
   the original due to known regex limits in parse_scene_descriptions.py
   (e.g. a number separated from its noun by "...and..." is not
   matched, so building/vehicle counts are undercounted in some
   descriptions). For non-exact frames, the closest telemetry
   configuration (by L1 distance in device-count space) within the
   same base scene is used as a fallback, and the distance is recorded
   in "match_distance" so results can be filtered by confidence.
   scene_007 has zero telemetry rows and is always left unmatched.

3. Sim_5_UAVs (Sim5_text.csv) -- matched via the real device-count file
   Confirmed: parse_scene_descriptions.py does NOT reproduce Sim_5's
   device counts (0% match, verified separately). Sim_5's actual
   per-frame device-count table, Sim5_scene_device_counts.csv, was
   supplied directly and derives device_count from CoPerception-UAVs'
   box annotations, not free-text parsing. Rebuilding each frame's
   "<scene_id>_alt<alt>_d<d1>-<d2>-<d3>-<d4>-<d5>" key from it and
   comparing to Sim5_text.csv gives an EXACT match for 100% of the 47
   complete 5-UAV frames (verified). The same exact/nearest-fallback
   mechanism as Sim_3 is used for robustness, but in practice every
   frame here matches exactly (match_distance = 0). Frames missing one
   or more of the 5 UAVs' device counts (2 frames, per
   sim5_scenes.csv's n_altitude_conflicts/n_complete_5uav_frames
   columns) are left unmatched.
"""

import csv
import os
import re
import subprocess
import sys
from collections import defaultdict

# ----------------------------- CONFIG ------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.dirname(HERE)
AIRCOP_CSV = os.path.join(DATASET, "ImagesDescriptions", "AirCop.csv")
REAL2_CSV = os.path.join(HERE, "real2_text.csv")
SIM3_CSV = os.path.join(HERE, "Sim3_text.csv")
SIM5_CSV = os.path.join(HERE, "Sim5_text.csv")
SIM5_DEVICE_COUNTS_CSV = os.path.join(DATASET, "TelemetryData", "Sim5", "Sim5_scene_device_counts.csv")
OUTPUT_CSV = os.path.join(HERE, "AirCop_merged.csv")
V1_CSV = os.path.join(DATASET, "AirCop_Text_Telemetry.csv")
V1_COLUMNS = ["image_path", "description_correct", "description_wrong", "event", "approximate_time",
              "telemetry_scene", "telemetry_uav_id", "telemetry_text"]
PARSE_DESCRIPTIONS_SCRIPT = os.path.join(os.path.dirname(DATASET), "code", "parse_scene_descriptions.py")
DEVICE_COUNTS_CSV = os.path.join(HERE, "scene_device_counts.csv")
DEVICE_COUNTS_LOG = os.path.join(HERE, "device_count_log.txt")
# ---------------------------------------------------------------------------

REAL2_PATH_PATTERN = re.compile(
    r"UAV(\d+)\\(\d+-\d+)-UAV\d+(-loss|-noise)?\.jpg", re.IGNORECASE
)
SIM3_PATH_PATTERN = re.compile(
    r"scene_(\d+)\\UAV(\d+)\\UAV\d+_frame_(\d+)\.", re.IGNORECASE
)
SIM5_PATH_PATTERN = re.compile(
    r"(\d+-\d+m)-(\d+)-UAV(\d+)\.", re.IGNORECASE
)


def generate_device_counts():
    """Runs the project's own parse_scene_descriptions.py against
    AirCop.csv to (re)generate scene_device_counts.csv, with default
    weights (houses=7, regular vehicles=1, emergency vehicles=3,
    invisible baseline=4), matching the usage examples in
    run_sim3_perframe.py / run_sim5_perframe.py."""
    subprocess.run(
        [
            sys.executable, PARSE_DESCRIPTIONS_SCRIPT, AIRCOP_CSV,
            "--out-csv", DEVICE_COUNTS_CSV,
            "--log-file", DEVICE_COUNTS_LOG,
        ],
        check=True,
    )


def load_device_counts():
    """Returns {image_path: device_count} from scene_device_counts.csv."""
    counts = {}
    with open(DEVICE_COUNTS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                counts[r["image_path"]] = int(r["device_count"])
            except (KeyError, ValueError):
                pass
    return counts


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_real2_lookup(real2_rows):
    """key = (capture_id, uav_id) -> telemetry text"""
    lookup = {}
    for r in real2_rows:
        capture_id = r["scene"].rsplit("/", 1)[-1]
        lookup[(capture_id, r["uav_id"])] = r["text"]
    return lookup


def build_sim3_device_count_pairs(aircop_rows, sim3_rows, device_counts_by_path):
    """
    Reconstructs each Sim_3_UAVs frame's (d1, d2, d3) device-count key
    from parse_scene_descriptions.py's output and matches it against
    Sim3_text.csv's "scene_XXX_d<d1>-<d2>-<d3>" scene labels.

    Returns:
      pairing: dict mapping id(aircop_row) -> (telemetry_scene, uav_text,
        match_status, distance)
      stats: (exact_frames, nearest_frames, total_frames) for logging
    """
    # telemetry text per (base_scene, d1, d2, d3, uav_id)
    telemetry_lookup = {}
    telemetry_triples_by_scene = defaultdict(set)
    for r in sim3_rows:
        m = re.match(r"(scene_\d+)_d(\d+)-(\d+)-(\d+)", r["scene"])
        if not m:
            continue
        base, d1, d2, d3 = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        telemetry_lookup[(base, d1, d2, d3, r["uav_id"])] = r["text"]
        telemetry_triples_by_scene[base].add((d1, d2, d3))

    # device counts per (base_scene, frame_id, uav_id), from parse_scene_descriptions.py
    per_frame_counts = defaultdict(dict)
    per_frame_rows = defaultdict(dict)
    for row in aircop_rows:
        p = row["image_path"]
        if "Sim_3_UAVs" not in p:
            continue
        m = SIM3_PATH_PATTERN.search(p)
        if not m:
            continue
        scene_num, uav_id, frame_id = m.groups()
        base = f"scene_{scene_num}"
        dc = device_counts_by_path.get(p)
        if dc is None:
            continue
        per_frame_counts[(base, frame_id)][uav_id] = dc
        per_frame_rows[(base, frame_id)][uav_id] = row

    pairing = {}
    exact_frames = 0
    nearest_frames = 0
    total_frames = 0

    for (base, frame_id), uav_counts in per_frame_counts.items():
        if base == "scene_007":
            continue
        if not all(u in uav_counts for u in ("1", "2", "3")):
            continue
        total_frames += 1
        triple = (uav_counts["1"], uav_counts["2"], uav_counts["3"])

        if triple in telemetry_triples_by_scene.get(base, set()):
            match_triple = triple
            distance = 0
            exact_frames += 1
        else:
            candidates = telemetry_triples_by_scene.get(base, set())
            if not candidates:
                continue
            match_triple = min(
                candidates,
                key=lambda t: sum(abs(a - b) for a, b in zip(t, triple)),
            )
            distance = sum(abs(a - b) for a, b in zip(match_triple, triple))
            nearest_frames += 1

        status = "matched_exact_device_count" if distance == 0 else "matched_nearest_device_count"
        for uav_id in ("1", "2", "3"):
            row = per_frame_rows[(base, frame_id)].get(uav_id)
            if row is None:
                continue
            key = (base,) + match_triple + (uav_id,)
            text = telemetry_lookup.get(key)
            if text is None:
                continue
            scene_label = f"{base}_d{match_triple[0]}-{match_triple[1]}-{match_triple[2]}"
            pairing[id(row)] = (scene_label, text, status, distance)

    return pairing, (exact_frames, nearest_frames, total_frames)


def load_sim5_device_counts():
    """Returns {image_path: device_count} from Sim5_scene_device_counts.csv
    (the real per-frame device-count table for Sim_5, derived from
    CoPerception-UAVs' box annotations -- NOT from parse_scene_descriptions.py,
    which was verified not to apply to Sim_5)."""
    counts = {}
    with open(SIM5_DEVICE_COUNTS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                counts[r["image_path"]] = int(r["device_count"])
            except (KeyError, ValueError):
                pass
    return counts


def build_sim5_device_count_pairs(aircop_rows, sim5_rows, device_counts_by_path):
    """
    Reconstructs each Sim_5_UAVs frame's (d1..d5) device-count key from
    Sim5_scene_device_counts.csv and matches it against Sim5_text.csv's
    "<scene_id>_alt<alt>_d<d1>-<d2>-<d3>-<d4>-<d5>" scene labels.
    Verified: 47/47 complete 5-UAV frames match exactly (100%).

    Returns:
      pairing: dict mapping id(aircop_row) -> (telemetry_scene, text,
        match_status, distance)
      stats: (exact_frames, nearest_frames, total_frames) for logging
    """
    telemetry_lookup = {}
    telemetry_tuples_by_scene = defaultdict(set)
    for r in sim5_rows:
        m = re.match(r"(.+)_alt(\d+)_d(\d+)-(\d+)-(\d+)-(\d+)-(\d+)", r["scene"])
        if not m:
            continue
        sid = m.group(1)
        d = tuple(int(m.group(i)) for i in range(3, 8))
        telemetry_lookup[(sid,) + d + (r["uav_id"],)] = r["text"]
        telemetry_tuples_by_scene[sid].add(d)

    per_frame_counts = defaultdict(dict)
    per_frame_rows = defaultdict(dict)
    for row in aircop_rows:
        p = row["image_path"]
        if "Sim_5_UAVs" not in p:
            continue
        m = SIM5_PATH_PATTERN.search(p)
        if not m:
            continue
        sid, ts, uav_id = m.groups()
        dc = device_counts_by_path.get(p)
        if dc is None:
            continue
        per_frame_counts[(sid, ts)][uav_id] = dc
        per_frame_rows[(sid, ts)][uav_id] = row

    pairing = {}
    exact_frames = 0
    nearest_frames = 0
    total_frames = 0

    for (sid, ts), uav_counts in per_frame_counts.items():
        if not all(str(u) in uav_counts for u in range(1, 6)):
            continue
        total_frames += 1
        tup = tuple(uav_counts[str(u)] for u in range(1, 6))

        if tup in telemetry_tuples_by_scene.get(sid, set()):
            match_tup = tup
            distance = 0
            exact_frames += 1
        else:
            candidates = telemetry_tuples_by_scene.get(sid, set())
            if not candidates:
                continue
            match_tup = min(
                candidates,
                key=lambda t: sum(abs(a - b) for a, b in zip(t, tup)),
            )
            distance = sum(abs(a - b) for a, b in zip(match_tup, tup))
            nearest_frames += 1

        status = "matched_exact_device_count" if distance == 0 else "matched_nearest_device_count"
        alt = sid.split("-")[1].rstrip("m")
        scene_label = f"{sid}_alt{alt}_d" + "-".join(str(x) for x in match_tup)
        for uav_id in (str(u) for u in range(1, 6)):
            row = per_frame_rows[(sid, ts)].get(uav_id)
            if row is None:
                continue
            key = (sid,) + match_tup + (uav_id,)
            text = telemetry_lookup.get(key)
            if text is None:
                continue
            pairing[id(row)] = (scene_label, text, status, distance)

    return pairing, (exact_frames, nearest_frames, total_frames)


def main():
    aircop_rows = load_rows(AIRCOP_CSV)
    real2_rows = load_rows(REAL2_CSV)
    sim3_rows = load_rows(SIM3_CSV)
    sim5_rows = load_rows(SIM5_CSV)

    real2_lookup = build_real2_lookup(real2_rows)

    generate_device_counts()
    device_counts_by_path = load_device_counts()
    sim3_pairing, sim3_frame_stats = build_sim3_device_count_pairs(
        aircop_rows, sim3_rows, device_counts_by_path
    )

    sim5_device_counts_by_path = load_sim5_device_counts()
    sim5_pairing, sim5_frame_stats = build_sim5_device_count_pairs(
        aircop_rows, sim5_rows, sim5_device_counts_by_path
    )

    stats = {
        "Real_2_UAVs": {"matched": 0, "unmatched": 0},
        "Sim_3_UAVs": {"matched_exact": 0, "matched_nearest": 0, "unmatched": 0},
        "Sim_5_UAVs": {"matched_exact": 0, "matched_nearest": 0, "unmatched": 0},
        "other": 0,
    }

    out_rows = []
    for row in aircop_rows:
        p = row["image_path"]
        new = dict(row)
        new["match_group"] = ""
        new["telemetry_scene"] = ""
        new["telemetry_uav_id"] = ""
        new["telemetry_text"] = ""
        new["match_status"] = ""
        new["match_distance"] = ""

        if "Real_2_UAVs" in p:
            new["match_group"] = "Real_2_UAVs"
            m = REAL2_PATH_PATTERN.search(p)
            if m:
                uav_id, capture_id, _suffix = m.groups()
                key = (capture_id, uav_id)
                if key in real2_lookup:
                    new["telemetry_scene"] = capture_id
                    new["telemetry_uav_id"] = uav_id
                    new["telemetry_text"] = real2_lookup[key]
                    new["match_status"] = "matched_exact_key"
                    new["match_distance"] = 0
                    stats["Real_2_UAVs"]["matched"] += 1
                else:
                    new["match_status"] = "no_telemetry_found"
                    stats["Real_2_UAVs"]["unmatched"] += 1
            else:
                new["match_status"] = "path_pattern_not_recognized"
                stats["Real_2_UAVs"]["unmatched"] += 1

        elif "Sim_5_UAVs" in p:
            new["match_group"] = "Sim_5_UAVs"
            pair = sim5_pairing.get(id(row))
            if pair is not None:
                telemetry_scene, text, status, distance = pair
                m = SIM5_PATH_PATTERN.search(p)
                uav_id = m.group(3) if m else ""
                new["telemetry_scene"] = telemetry_scene
                new["telemetry_uav_id"] = uav_id
                new["telemetry_text"] = text
                new["match_status"] = status
                new["match_distance"] = distance
                if status == "matched_exact_device_count":
                    stats["Sim_5_UAVs"]["matched_exact"] += 1
                else:
                    stats["Sim_5_UAVs"]["matched_nearest"] += 1
            else:
                new["match_status"] = "no_device_count_or_incomplete_5uav_frame"
                stats["Sim_5_UAVs"]["unmatched"] += 1

        elif "Sim_3_UAVs" in p:
            new["match_group"] = "Sim_3_UAVs"
            if "\\scene_007\\" in p:
                new["match_status"] = "no_telemetry_recorded_for_scene_007"
                stats["Sim_3_UAVs"]["unmatched"] += 1
            else:
                pair = sim3_pairing.get(id(row))
                if pair is not None:
                    telemetry_scene, text, status, distance = pair
                    m = SIM3_PATH_PATTERN.search(p)
                    uav_id = m.group(2) if m else ""
                    new["telemetry_scene"] = telemetry_scene
                    new["telemetry_uav_id"] = uav_id
                    new["telemetry_text"] = text
                    new["match_status"] = status
                    new["match_distance"] = distance
                    if status == "matched_exact_device_count":
                        stats["Sim_3_UAVs"]["matched_exact"] += 1
                    else:
                        stats["Sim_3_UAVs"]["matched_nearest"] += 1
                else:
                    new["match_status"] = "no_device_count_or_no_telemetry_for_scene"
                    stats["Sim_3_UAVs"]["unmatched"] += 1

        else:
            new["match_group"] = "unknown"
            new["match_status"] = "unknown_group"
            stats["other"] += 1

        out_rows.append(new)

    fieldnames = list(aircop_rows[0].keys()) + [
        "match_group",
        "telemetry_scene",
        "telemetry_uav_id",
        "telemetry_text",
        "match_status",
        "match_distance",
    ]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)
    with open(V1_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=V1_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {len(out_rows)} rows to {V1_CSV}")

    exact_frames, nearest_frames, total_frames = sim3_frame_stats
    print(f"Wrote {len(out_rows)} rows to {OUTPUT_CSV}")
    print(f"Sim_3_UAVs frame-level match rate (scenes 001-006): "
          f"{exact_frames}/{total_frames} exact "
          f"({100*exact_frames/total_frames:.1f}%), "
          f"{nearest_frames}/{total_frames} nearest-fallback "
          f"({100*nearest_frames/total_frames:.1f}%)")
    s5_exact, s5_nearest, s5_total = sim5_frame_stats
    if s5_total:
        print(f"Sim_5_UAVs frame-level match rate: "
              f"{s5_exact}/{s5_total} exact ({100*s5_exact/s5_total:.1f}%), "
              f"{s5_nearest}/{s5_total} nearest-fallback "
              f"({100*s5_nearest/s5_total:.1f}%)")
    print("Summary:", stats)


if __name__ == "__main__":
    main()