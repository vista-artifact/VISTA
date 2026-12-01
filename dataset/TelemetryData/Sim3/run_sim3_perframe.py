"""
Per-frame network telemetry for AirCopBench Sim3.

One JSONL record is written per (scene_id, frame_id).
The three UAVs observe the same scene simultaneously at each frame,
so all three UAV telemetry fields appear in the same record.

ns-3 is run once per unique (scene_id, uav1_devices, uav2_devices,
uav3_devices) configuration.  Frames that share the same device counts
within a scene receive the same telemetry result.  This is correct
because the network topology (UAV positions, device distribution) is
identical for the same configuration, and UAV positions are fixed
within a scene.

Inputs:
  sim3_scenes.csv               -- from create_sim3_positions.py
                                    (UAV positions from YAML files)
  aircop_device_counts.csv      -- from parse_scene_descriptions.py
                                    (per-frame ground device counts)

Optional:
  --point-clouds-dir            -- base directory of the point_clouds
                                    folder.  When provided, each output
                                    record includes point cloud file
                                    paths for all three UAVs.

Output:
  sim3_perframe_telemetry.jsonl -- one record per (scene_id, frame_id)

Usage:
    python3 run_sim3_perframe.py sim3_scenes.csv \
        --ns3-root ./ns-3-dev \
        --description-counts-csv aircop_device_counts.csv \
        --point-clouds-dir /path/to/AirCopBench/Sim_3_UAVs/Samples/point_clouds \
        --out-dir sim3_perframe_runs \
        --out-jsonl sim3_perframe_telemetry.jsonl

python3 run_sim3_perframe.py sim3_scenes.csv --ns3-root ./ns-3.48 --description-counts-csv Sim3_scene_device_counts.csv --point-clouds-dir ./point_clouds --out-dir sim3_perframe_runs  --out-jsonl sim3_perframe_telemetry.jsonl

"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

# ----- Physical-layer constants (ICWS paper, Section VI-B) ------------
TX_POWER_DBM         = 20.0
CARRIER_FREQUENCY_HZ = 3.3e9
BANDWIDTH_HZ         = 5e6
RECEIVER_NF_DB       = 7.0       # assumption; verify against paper ref [41]
PHY_EFFICIENCY_ETA   = 0.6
SIM_DURATION_S       = 15.0

# ----- Path patterns --------------------------------------------------
FRAME_RE = re.compile(r"_frame_(\d+)\.\w+$",  re.IGNORECASE)
SIM3_RE  = re.compile(r"^scene_\d+$")


def friis_rss_dbm(d_m):
    if d_m <= 0:
        return TX_POWER_DBM
    fspl = (20 * math.log10(d_m)
            + 20 * math.log10(CARRIER_FREQUENCY_HZ)
            - 147.55)
    return TX_POWER_DBM - fspl


def thermal_noise_dbm():
    return -174.0 + 10 * math.log10(BANDWIDTH_HZ) + RECEIVER_NF_DB


def shannon_service_rate_kbps(rss_dbm):
    noise = thermal_noise_dbm()
    snr   = 10 ** ((rss_dbm - noise) / 10.0)
    return PHY_EFFICIENCY_ETA * BANDWIDTH_HZ * math.log2(1 + snr) / 1000.0


def enrich(telemetry):
    """Add per-UAV RSS, SNR, service rate, and utilization rho."""
    for uav in ("1", "2", "3"):
        dist = float(telemetry.get(f"uav{uav}_avg_slant_dist_m") or 0)
        inj  = float(telemetry.get(f"uav{uav}_injected_load_kbps") or 0)
        rss  = friis_rss_dbm(dist)
        snr  = rss - thermal_noise_dbm()
        mu   = shannon_service_rate_kbps(rss)
        rho  = inj / mu if mu > 0 else 0.0
        telemetry[f"uav{uav}_rss_dbm"]           = round(rss, 2)
        telemetry[f"uav{uav}_snr_db"]            = round(snr, 2)
        telemetry[f"uav{uav}_service_rate_kbps"] = round(mu, 2)
        telemetry[f"uav{uav}_utilization_rho"]   = round(rho, 4)
    return telemetry


def load_scenes(path):
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[row["scene_id"]] = row
    return rows


def pos(row, uav, coord):
    v = row.get(f"{uav}_{coord}_m", "")
    return float(v) if v not in ("", "None", None) else None


def extract_frame_id(image_path):
    m = FRAME_RE.search(image_path)
    return m.group(1) if m else None


def load_frame_counts(path):
    """Returns:
      counts:  {(scene_id, frame_id, uav_id): device_count}
      paths:   {(scene_id, frame_id, uav_id): image_path}
    """
    counts, paths = {}, {}
    if path is None:
        return counts, paths
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            sid  = row.get("scene_id", "")
            uid  = row.get("uav_id", "")
            ip   = row.get("image_path", "")
            if not (sid and uid and SIM3_RE.match(sid)):
                continue
            fid = extract_frame_id(ip)
            if not fid:
                continue
            key = (sid, fid, uid)
            try:
                counts[key] = int(row["device_count"])
                paths[key]  = ip
            except (KeyError, ValueError):
                pass
    return counts, paths


def find_pointcloud_path(pc_dir, scene_id, uav_id, frame_id):
    """Searches for a point cloud file matching (scene, UAV, frame).
    Tries common extensions and subfolder structures.
    Returns the path as a string if found, else None."""
    if pc_dir is None:
        return None
    base = Path(pc_dir) / scene_id / f"UAV{uav_id}"
    stems = [
        f"UAV{uav_id}_frame_{frame_id}",
        f"frame_{frame_id}",
    ]
    extensions = [".pcd", ".ply", ".bin", ".npy"]
    for stem in stems:
        for ext in extensions:
            candidate = base / f"{stem}{ext}"
            if candidate.exists():
                return str(candidate)
    return None


def run_ns3(ns3_root, scene_row, d1, d2, d3, out_prefix, rng_seed):
    out_abs = Path(out_prefix).resolve()
    out_abs.parent.mkdir(parents=True, exist_ok=True)

    args_dict = {
        "uav1X": pos(scene_row, "uav1", "x"),
        "uav1Y": pos(scene_row, "uav1", "y"),
        "uav1Z": pos(scene_row, "uav1", "alt"),
        "uav2X": pos(scene_row, "uav2", "x"),
        "uav2Y": pos(scene_row, "uav2", "y"),
        "uav2Z": pos(scene_row, "uav2", "alt"),
        "uav3X": pos(scene_row, "uav3", "x"),
        "uav3Y": pos(scene_row, "uav3", "y"),
        "uav3Z": pos(scene_row, "uav3", "alt"),
        "uav1Devices": d1,
        "uav2Devices": d2,
        "uav3Devices": d3,
        "outPrefix":   str(out_abs),
        "rngSeed":     rng_seed,
    }
    cli = " ".join(f"--{k}={v}" for k, v in args_dict.items())
    subprocess.run(
        ["./ns3", "run", f"sim3_telemetry_capture {cli}"],
        cwd=ns3_root, check=True,
    )
    return out_abs.parent / f"{out_abs.name}_sim3_telemetry.csv"


def load_telemetry(csv_path):
    with open(csv_path, newline="") as f:
        return next(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes_csv")
    parser.add_argument("--ns3-root",             required=True, type=Path)
    parser.add_argument("--description-counts-csv", type=Path, default=None)
    parser.add_argument("--point-clouds-dir",     type=Path, default=None,
                        help="Root of the point_clouds folder. When given, "
                             "point cloud file paths are added to each record.")
    parser.add_argument("--out-dir",   type=Path, default=Path("sim3_perframe_runs"))
    parser.add_argument("--out-jsonl", default="sim3_perframe_telemetry.jsonl")
    parser.add_argument("--log-file",  default="run_sim3_perframe_log.txt")
    args = parser.parse_args()

    args.out_dir.mkdir(exist_ok=True)
    scenes             = load_scenes(args.scenes_csv)
    frame_counts, frame_paths = load_frame_counts(args.description_counts_csv)
    log_lines          = []

    # ---- Group all (scene, frame) pairs by device-count configuration.
    # Two frames with the same (scene, d1, d2, d3) share one ns-3 run.
    scene_frame_map = defaultdict(set)
    for (sid, fid, _) in frame_counts:
        scene_frame_map[sid].add(fid)

    # config_key = (scene_id, d1, d2, d3)
    # For each config: which frames belong to it, and the cached telemetry
    config_to_frames = defaultdict(list)

    for sid in sorted(scene_frame_map):
        if pos(scenes.get(sid, {}), "uav1", "alt") is None:
            log_lines.append(f"{sid}: positions unknown, all frames skipped.")
            print(f"[SKIP] {sid}")
            continue
        for fid in sorted(scene_frame_map[sid]):
            d1 = frame_counts.get((sid, fid, "1"), 0)
            d2 = frame_counts.get((sid, fid, "2"), 0)
            d3 = frame_counts.get((sid, fid, "3"), 0)
            config_to_frames[(sid, d1, d2, d3)].append(fid)

    # ---- Run ns-3 once per unique configuration (cached) ----------------
    cache = {}   # config_key -> enriched telemetry dict
    total_unique = len(config_to_frames)
    done = 0

    for config_key in sorted(config_to_frames):
        sid, d1, d2, d3 = config_key
        if config_key in cache:
            continue
        scene_row = scenes[sid]
        run_tag  = f"{sid}_d{d1}-{d2}-{d3}"
        out_pref = str(args.out_dir / run_tag)
        # Deterministic seed per configuration so runs are reproducible
        rng_seed = abs(hash(run_tag)) % 65535 + 1

        csv_path = run_ns3(
            args.ns3_root, scene_row,
            d1, d2, d3,
            out_pref, rng_seed,
        )
        t = load_telemetry(csv_path)
        t = enrich(t)
        cache[config_key] = t
        done += 1
        n_frames = len(config_to_frames[config_key])
        print(f"[{done}/{total_unique}] {sid} dev=[{d1},{d2},{d3}] "
              f"covers {n_frames} frame(s)")

    # ---- Write one JSONL record per (scene, frame) ----------------------
    all_records = []

    for config_key, frame_list in config_to_frames.items():
        sid, d1, d2, d3 = config_key
        scene_row = scenes.get(sid, {})

        for fid in frame_list:
            image_paths = {}
            for uid in ("1", "2", "3"):
                ip = frame_paths.get((sid, fid, uid))
                if ip:
                    image_paths[f"UAV{uid}"] = ip

            pointcloud_paths = {}
            if args.point_clouds_dir:
                for uid in ("1", "2", "3"):
                    pc = find_pointcloud_path(
                        args.point_clouds_dir, sid, uid, fid)
                    if pc:
                        pointcloud_paths[f"UAV{uid}"] = pc

            record = {
                "scene_id":         sid,
                "frame_id":         fid,
                "image_paths":      image_paths,
                "pointcloud_paths": pointcloud_paths,
                "uav_positions_m": {
                    "UAV1": [pos(scene_row,"uav1","x"),
                              pos(scene_row,"uav1","y"),
                              pos(scene_row,"uav1","alt")],
                    "UAV2": [pos(scene_row,"uav2","x"),
                              pos(scene_row,"uav2","y"),
                              pos(scene_row,"uav2","alt")],
                    "UAV3": [pos(scene_row,"uav3","x"),
                              pos(scene_row,"uav3","y"),
                              pos(scene_row,"uav3","alt")],
                },
                "telemetry": cache.get(config_key, {}),
            }
            all_records.append((sid, fid, record))

    all_records.sort(key=lambda x: (x[0], x[1]))

    with open(args.out_jsonl, "w") as out_file:
        for _, _, record in all_records:
            out_file.write(json.dumps(record) + "\n")

    print(f"\nWrote {len(all_records)} per-frame records.")
    print(f"Ran {len(cache)} unique ns-3 configurations (cache saved "
          f"{len(all_records) - len(cache)} redundant runs).")

    with open(args.log_file, "w") as f:
        f.write("\n".join(log_lines))


if __name__ == "__main__":
    main()
