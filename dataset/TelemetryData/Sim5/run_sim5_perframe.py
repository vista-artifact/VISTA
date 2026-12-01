"""
Per-frame network telemetry for AirCopBench Sim5.

One JSONL record is written per (scene_id, timestamp) frame, where
"scene_id" is the sequence identifier and "timestamp" is the capture
instant parsed from the CoPerception-UAVs-derived filenames (see
create_sim5_positions.py). The five UAVs observe the same frame
simultaneously, so all five UAV telemetry fields appear in one record.

ns-3 is run once per unique (scene_id, altitude_m, uav1..5_devices)
configuration; frames sharing the same altitude and device counts
within a scene reuse the cached result. This is correct under the
same star-topology model used for Sim3: each UAV serves its own
disc-shaped ground cluster, so throughput/delay/loss depend only on
altitude (-> footprint radius) and device count, not on absolute
horizontal UAV position (see sim5_telemetry_capture.cc header for the
full justification).

Inputs:
  sim5_scenes.csv               -- from create_sim5_positions.py
                                    (per-scene altitude audit table)
  aircop_sim5_device_counts.csv -- from parse_scene_descriptions.py,
                                    reused for Sim5
                                    (per-frame per-UAV device counts,
                                    same schema as used for Sim3)

Output:
  sim5_perframe_telemetry.jsonl -- one record per (scene_id, timestamp)

Note on modalities: unlike Sim3, CoPerception-UAVs (Sim5's source
dataset) provides RGB imagery, semantic segmentation, and 2D/3D box
annotations, but no LiDAR point clouds (Hu et al., 2022, "Sensor
setup"). This script therefore does not attempt to resolve
point-cloud paths.

Usage:
    python3 run_sim5_perframe.py sim5_scenes.csv   --ns3-root ./ns-3.48  --device-counts-csv Sim5_scene_device_counts.csv   --out-dir sim5_perframe_runs --out-jsonl sim5_perframe_telemetry.jsonl
"""

import argparse
import csv
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

N_UAVS = 5

FILENAME_RE = re.compile(
    r"(?P<seq>\d+)-(?P<alt>\d+)m-(?P<ts>\d+)-UAV(?P<uav>\d+)\.(?:png|jpg)$",
    re.IGNORECASE,
)


def parse_filename(image_path):
    m = FILENAME_RE.search(image_path)
    if not m:
        return None
    return m.group("seq"), int(m.group("alt")), m.group("ts"), m.group("uav")


def load_scene_altitudes(path):
    """Reads sim5_scenes.csv. Returns {scene_id: set(altitude_m)} for
    a quick cross-check against per-frame altitudes parsed later."""
    table = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            alts = {int(a) for a in row["altitude_m"].split(";") if a}
            table[row["scene_id"]] = alts
    return table


def load_frame_counts(path):
    """Returns:
      counts: {(scene_id, timestamp, uav_id): device_count}
      paths:  {(scene_id, timestamp, uav_id): image_path}
      altitude: {(scene_id, timestamp): altitude_m}
    """
    counts, paths, altitude = {}, {}, {}
    n_unparsed = 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ip = row.get("image_path", "")
            parsed = parse_filename(ip)
            if parsed is None:
                n_unparsed += 1
                continue
            seq, alt, ts, uav_from_name = parsed
            sid = row.get("scene_id", seq)
            uid = row.get("uav_id", uav_from_name)
            key = (sid, ts, uid)
            try:
                counts[key] = int(row["device_count"])
                paths[key] = ip
                altitude[(sid, ts)] = alt
            except (KeyError, ValueError):
                pass
    if n_unparsed:
        print(f"[WARN] {n_unparsed} row(s) skipped: unparseable image_path.")
    return counts, paths, altitude


def run_ns3(ns3_root, altitude_m, device_counts, out_prefix, rng_seed):
    out_abs = Path(out_prefix).resolve()
    out_abs.parent.mkdir(parents=True, exist_ok=True)

    args_dict = {"altitudeM": altitude_m}
    for i in range(N_UAVS):
        args_dict[f"uav{i + 1}Devices"] = device_counts[i]
    args_dict["outPrefix"] = str(out_abs)
    args_dict["rngSeed"] = rng_seed

    cli = " ".join(f"--{k}={v}" for k, v in args_dict.items())
    subprocess.run(
        ["./ns3", "run", f"sim5_telemetry_capture {cli}"],
        cwd=ns3_root, check=True,
    )
    return out_abs.parent / f"{out_abs.name}_sim5_telemetry.csv"


def load_telemetry(csv_path):
    with open(csv_path, newline="") as f:
        return next(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes_csv")
    parser.add_argument("--ns3-root", required=True, type=Path)
    parser.add_argument("--device-counts-csv", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path,
                         default=Path("sim5_perframe_runs"))
    parser.add_argument("--out-jsonl", default="sim5_perframe_telemetry.jsonl")
    parser.add_argument("--log-file", default="run_sim5_perframe_log.txt")
    args = parser.parse_args()

    args.out_dir.mkdir(exist_ok=True)
    scene_altitudes = load_scene_altitudes(args.scenes_csv)
    frame_counts, frame_paths, frame_altitude = \
        load_frame_counts(args.device_counts_csv)
    log_lines = []

    # ---- Group all (scene, timestamp) frames by device-count config.
    frame_keys = sorted({(sid, ts) for (sid, ts, _uid) in frame_counts})

    config_to_frames = defaultdict(list)
    for (sid, ts) in frame_keys:
        alt = frame_altitude.get((sid, ts))
        if alt is None:
            log_lines.append(f"{sid}/{ts}: no altitude parsed, frame skipped.")
            continue
        if sid in scene_altitudes and alt not in scene_altitudes[sid]:
            log_lines.append(
                f"{sid}/{ts}: altitude {alt}m not listed in sim5_scenes.csv "
                f"for this scene; proceeding with the filename-parsed value.")
        d = tuple(
            frame_counts.get((sid, ts, str(u)), 0) for u in range(1, N_UAVS + 1)
        )
        config_key = (sid, alt) + d
        config_to_frames[config_key].append((sid, ts))

    # ---- Run ns-3 once per unique configuration (cached) -----------------
    cache = {}
    total_unique = len(config_to_frames)
    done = 0

    for config_key in sorted(config_to_frames):
        sid, alt, *d = config_key
        d = tuple(d)
        scene_row = scene_altitudes.get(sid)
        if scene_row is None:
            log_lines.append(f"{sid}: no entry in sim5_scenes.csv, "
                              f"config {config_key} skipped.")
            print(f"[SKIP] {sid} alt={alt} dev={list(d)}")
            continue

        run_tag = f"{sid}_alt{alt}_d" + "-".join(str(x) for x in d)
        out_pref = str(args.out_dir / run_tag)
        rng_seed = abs(hash(run_tag)) % 65535 + 1

        csv_path = run_ns3(args.ns3_root, alt, d, out_pref, rng_seed)
        t = load_telemetry(csv_path)
        cache[config_key] = t
        done += 1
        n_frames = len(config_to_frames[config_key])
        print(f"[{done}/{total_unique}] {sid} alt={alt} dev={list(d)} "
              f"covers {n_frames} frame(s)")

    # ---- Write one JSONL record per (scene, timestamp) -------------------
    all_records = []

    for config_key, frames in config_to_frames.items():
        sid, alt, *d = config_key
        if config_key not in cache:
            continue

        for (fsid, ts) in frames:
            image_paths = {}
            for u in range(1, N_UAVS + 1):
                ip = frame_paths.get((fsid, ts, str(u)))
                if ip:
                    image_paths[f"UAV{u}"] = ip

            record = {
                "scene_id": fsid,
                "timestamp": ts,
                "altitude_m": alt,
                "image_paths": image_paths,
                "telemetry": cache[config_key],
            }
            all_records.append((fsid, ts, record))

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
