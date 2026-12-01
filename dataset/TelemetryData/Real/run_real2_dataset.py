"""
Orchestrates real-world (2-UAV) telemetry generation for AirCopBench.

One ns-3 run per BASE scene, not per image variant. AirCopBench's
"-loss"/"-noise" suffixes are post-processing applied to the image
file (Noise Injection / Partial Masking, per the paper's Derived Data
methodology), not separate physical captures. The drone positions,
device count, and network state at the moment of capture are the
same regardless of which degraded version of the image exists, so
they share one telemetry record, not one each.

The run manifest is the UNION of two sources:
  1. real2_scenes.csv (from parse_real2_annotations.py) - the 210
     scenes covered by the official Real2_Sample.json.
  2. scene_device_counts.csv (from parse_scene_descriptions.py) - any
     base scene_id found in your own descriptions, INCLUDING scenes
     with zero official annotation at all (confirmed case: scene
     23-00000004 has no records anywhere in the 421-record official
     file; only its -loss/-noise descriptions exist).

When a base scene has multiple description rows (one per image
variant), the BASE (undegraded) row's device count is used and any
-loss/-noise variant rows for that UAV are ignored, since a degraded
image's description can under- or over-count what the degradation
itself obscures. A degraded variant's description is used only when
no base row exists at all for that (scene_id, uav_id), and that
fallback is logged explicitly rather than silently blended in.

For any base scene with no matching official annotation:
  - uav1Active/uav2Active are the union of official presence and
    description-confirmed presence (a description proves the image
    exists even if the official *sample* file omits it).
  - event1to2/event2to1 default to False (no collaboration data
    exists to derive them from).
  - altitude1M/altitude2M default to 40 m (the ICWS baseline).
  - The output record's run_args includes "official_annotation_found":
    false, so this is traceable, not silently indistinguishable from
    a scene that really did have no collaboration event.

Usage:
    python3 run_real2_dataset.py real2_scenes.csv \
        --ns3-root /path/to/ns-3-dev \
        --description-counts-csv scene_device_counts.csv \
        --image-dir /path/to/aircopbench/real2/images
"""

import argparse
import csv
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

# Physical-layer constants for the analytical enrichment layer below.
# Matched to the ICWS paper's Section VI-B where stated; flagged where
# not. This mirrors the paper's own architecture: RSS/SNR/service-rate
# are a separate analytical step from the network simulation itself,
# not computed inside ns-3 (ns-3 has its own internal PHY error model,
# a different mechanism for a related purpose, as noted in
# real2_telemetry_capture.cc).
TX_POWER_DBM = 20.0              # ICWS paper: Pt = 20 dBm
CARRIER_FREQUENCY_HZ = 3.3e9     # ICWS paper: 3.3 GHz
BANDWIDTH_HZ = 5e6               # ICWS paper default: 5 MHz
RECEIVER_NOISE_FIGURE_DB = 7.0   # ASSUMPTION: paper cites a reference ([41]) for this
                                  # but the excerpt available does not state the number;
                                  # 7 dB is a commonly cited typical receiver NF. Override
                                  # with the paper's actual reference value if you have it.
PHY_EFFICIENCY_ETA = 0.6         # ICWS paper: eta = 0.6


def friis_rss_dbm(distance_m, tx_power_dbm=TX_POWER_DBM, freq_hz=CARRIER_FREQUENCY_HZ):
    """Free-space path loss (Friis), in the same form used to justify
    the carrier-frequency choice in real2_telemetry_capture.cc."""
    if distance_m <= 0:
        return tx_power_dbm
    fspl_db = 20.0 * math.log10(distance_m) + 20.0 * math.log10(freq_hz) - 147.55
    return tx_power_dbm - fspl_db


def thermal_noise_dbm(bandwidth_hz=BANDWIDTH_HZ, nf_db=RECEIVER_NOISE_FIGURE_DB):
    """N = -174 + 10*log10(B) + NF, exactly the ICWS paper's formula."""
    return -174.0 + 10.0 * math.log10(bandwidth_hz) + nf_db


def shannon_service_rate_kbps(rss_dbm, noise_dbm, bandwidth_hz=BANDWIDTH_HZ, eta=PHY_EFFICIENCY_ETA):
    """Shannon-capacity-based throughput proxy scaled by the PHY
    efficiency factor, exactly the ICWS paper's mu estimation method."""
    snr_linear = 10.0 ** ((rss_dbm - noise_dbm) / 10.0)
    capacity_bps = bandwidth_hz * math.log2(1.0 + snr_linear)
    return eta * capacity_bps / 1000.0


def enrich_telemetry(telemetry):
    """Adds RSS, SNR, analytical service rate, and utilization (rho)
    per UAV to the raw ns-3 telemetry row. Computed from this run's
    own altitude/distance (not from AERPAW's measured values, since
    this is the real-world 2-UAV case, not a swarm validated directly
    against AERPAW), so treat these as a same-methodology estimate,
    not a recovered measurement.

    Utilization rho = offered load / analytical service rate, using
    the realized device-traffic throughput from ns-3 as the offered
    load proxy for this 15 s window.
    """
    noise_dbm = thermal_noise_dbm()
    for uav in ("1", "2"):
        active = telemetry.get(f"uav{uav}_active") == "1"
        if not active:
            telemetry[f"uav{uav}_rss_dbm"] = 0.0
            telemetry[f"uav{uav}_snr_db"] = 0.0
            telemetry[f"uav{uav}_service_rate_kbps"] = 0.0
            telemetry[f"uav{uav}_utilization_rho"] = 0.0
            continue

        distance = float(telemetry[f"uav{uav}_avg_slant_dist_m"])
        rss = friis_rss_dbm(distance)
        snr = rss - noise_dbm
        service_rate = shannon_service_rate_kbps(rss, noise_dbm)
        # rho uses the injected (offered) load, not rx_throughput.
        # rx_throughput underestimates the true offered load when
        # loss > 0; the injected load is the correct numerator for rho
        # in any queuing-stability analysis (e.g. ICWS paper's rho_j < 1).
        injected_load = float(telemetry.get(f"uav{uav}_injected_load_kbps", 0.0))
        rho = injected_load / service_rate if service_rate > 0 else 0.0

        telemetry[f"uav{uav}_rss_dbm"] = round(rss, 2)
        telemetry[f"uav{uav}_snr_db"] = round(snr, 2)
        telemetry[f"uav{uav}_service_rate_kbps"] = round(service_rate, 2)
        telemetry[f"uav{uav}_utilization_rho"] = round(rho, 4)

    return telemetry


def to_bool(s):
    return str(s).strip().lower() == "true"


def load_official_scenes(path):
    """Returns {scene_id: row} from real2_scenes.csv."""
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[row["scene_id"]] = row
    return rows


def load_description_data(path, log_lines):
    """Returns (device_counts, scenes):
      device_counts: {(scene_id, uav_id): reconciled_device_count}
      scenes: {scene_id: {"uav_ids": set(), "image_paths": [...]}}

    Prefers the BASE (undegraded) description for device counts: if a
    base row exists for a (scene_id, uav_id), it is used and any
    -loss/-noise variant rows for that same UAV are ignored entirely,
    since a degraded image's description can under- or over-count
    objects the degradation itself obscures, making it a less
    reliable source than the clean original. A degraded variant's
    description is used ONLY when no base row exists at all for that
    (scene_id, uav_id), and that fallback is logged explicitly.
    """
    raw = defaultdict(list)   # (scene_id, uav_id) -> [{"variant", "device_count", "image_path"}, ...]
    if path is None:
        return {}, {}

    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            scene_id = row.get("scene_id")
            uav_id = row.get("uav_id")
            if not scene_id or not uav_id:
                continue
            raw[(scene_id, uav_id)].append({
                "variant": row.get("variant", "") or "(base)",
                "device_count": int(row["device_count"]),
                "image_path": row.get("image_path", ""),
            })

    device_counts = {}
    scenes = {}
    for (scene_id, uav_id), entries in raw.items():
        base_entries = [e for e in entries if not e["variant"] or e["variant"] == "(base)"]

        if base_entries:
            chosen = base_entries[0]
            if len(base_entries) > 1 and len({e["device_count"] for e in base_entries}) > 1:
                detail = ", ".join(str(e["device_count"]) for e in base_entries)
                log_lines.append(f"{scene_id} UAV{uav_id}: multiple base rows disagree "
                                  f"({detail}) -> using the first one, {chosen['device_count']}")
            device_counts[(scene_id, uav_id)] = chosen["device_count"]
        else:
            # No base description exists; fall back to a degraded
            # variant rather than dropping this UAV entirely, but
            # flag it since it's a less reliable source.
            chosen = entries[0]
            log_lines.append(f"{scene_id} UAV{uav_id}: no base description found, "
                              f"falling back to '{chosen['variant']}' variant "
                              f"(device_count={chosen['device_count']})")
            device_counts[(scene_id, uav_id)] = chosen["device_count"]

        scene_entry = scenes.setdefault(scene_id, {"uav_ids": set(), "image_paths": []})
        scene_entry["uav_ids"].add(uav_id)
        scene_entry["image_paths"].extend(e["image_path"] for e in entries)

    return device_counts, scenes


def build_manifest(official_scenes, description_scenes):
    """Union of official scenes and description-only scenes, at base
    scene_id granularity (one entry per physical scene, not per image
    variant).

    Returns a list of (scene_id, official_row_or_None,
    description_uav_ids_or_None, image_paths) tuples.
    """
    manifest = []
    covered = set()

    for scene_id, info in description_scenes.items():
        official_row = official_scenes.get(scene_id)
        manifest.append((scene_id, official_row, info["uav_ids"], info["image_paths"]))
        covered.add(scene_id)

    for scene_id, row in official_scenes.items():
        if scene_id not in covered:
            manifest.append((scene_id, row, None, []))

    return manifest


def derive_run_args(scene_id, official_row, description_uav_ids, device_counts):
    """Builds ns-3 CLI args for one base scene.

    uav1Active/uav2Active are the UNION of official presence and
    description-confirmed presence: a description proves the image
    exists even if the official *sample* file (Real2_Sample.json is
    explicitly a sample, not necessarily the complete set) omits it.
    Official "not present" never overrides description-confirmed
    presence; it can only add presence the description didn't show.

    If official_row is None, no official annotation exists for this
    scene at all: event flags default to False and altitude defaults
    to 40 m (the ICWS baseline), flagged via 'official_annotation_found'.
    """
    has_official = official_row is not None
    description_uav_ids = description_uav_ids or set()

    if has_official:
        uav1_active_official = to_bool(official_row["uav1_present"])
        uav2_active_official = to_bool(official_row["uav2_present"])
        uav1_default = int(official_row["uav1_object_count"]) if official_row["uav1_object_count"] else 0
        uav2_default = int(official_row["uav2_object_count"]) if official_row["uav2_object_count"] else 0
        event1to2 = to_bool(official_row["uav1_collab_when"]) and official_row["uav1_collab_who"] == "2"
        event2to1 = to_bool(official_row["uav2_collab_when"]) and official_row["uav2_collab_who"] == "1"
        altitude1 = int(official_row["uav1_altitude_tier_m"]) if official_row.get("uav1_altitude_tier_m") else 40
        altitude2 = int(official_row["uav2_altitude_tier_m"]) if official_row.get("uav2_altitude_tier_m") else 40
    else:
        uav1_active_official = False
        uav2_active_official = False
        uav1_default = 0
        uav2_default = 0
        event1to2 = False
        event2to1 = False
        altitude1 = 40
        altitude2 = 40

    uav1_active = uav1_active_official or ("1" in description_uav_ids)
    uav2_active = uav2_active_official or ("2" in description_uav_ids)

    uav1_devices = device_counts.get((scene_id, "1"), uav1_default)
    uav2_devices = device_counts.get((scene_id, "2"), uav2_default)

    run_args = {
        "uav1Active": uav1_active,
        "uav2Active": uav2_active,
        "uav1Devices": uav1_devices,
        "uav2Devices": uav2_devices,
        "altitude1M": altitude1,
        "altitude2M": altitude2,
        "event1to2": event1to2,
        "event2to1": event2to1,
    }
    return run_args, has_official


def run_scene(ns3_root, scene_id, run_args, out_dir):
    # Resolve to absolute path: ns-3 runs with cwd=ns3_root, so a
    # relative out_dir would be interpreted relative to ns3_root, not
    # relative to this script.  Absolute paths are unambiguous.
    out_dir_abs = Path(out_dir).resolve()
    out_dir_abs.mkdir(parents=True, exist_ok=True)
    out_prefix = out_dir_abs / scene_id
    cli_args = " ".join(f"--{k}={v}" for k, v in run_args.items())
    cli_args += f" --outPrefix={out_prefix}"
    subprocess.run(
        ["./ns3", "run", f"real2_telemetry_capture {cli_args}"],
        cwd=ns3_root, check=True,
    )
    return out_dir_abs / f"{scene_id}_real2_telemetry.csv"


def load_telemetry(csv_path):
    with open(csv_path, newline="") as f:
        return next(csv.DictReader(f))


def find_images(image_dir, scene_id, description_image_paths):
    """Image paths attached to one telemetry record: every variant of
    this base scene (original, -loss, -noise, ...), since they all
    share this one telemetry result."""
    if description_image_paths:
        return sorted(set(description_image_paths))
    if image_dir is None:
        return []
    return sorted(str(p) for p in Path(image_dir).rglob(f"{scene_id}-UAV*.*"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes_csv")
    parser.add_argument("--ns3-root", required=True, type=Path)
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--description-counts-csv", type=Path, default=None,
                         help="scene_device_counts.csv from parse_scene_descriptions.py; "
                              "also supplies any base scene not present in the official "
                              "annotation file at all")
    parser.add_argument("--out-dir", type=Path, default=Path("real2_runs"))
    parser.add_argument("--out-jsonl", default="real2_telemetry_dataset.jsonl")
    parser.add_argument("--log-file", default="run_real2_dataset_log.txt")
    args = parser.parse_args()

    args.out_dir.mkdir(exist_ok=True)
    log_lines = []

    official_scenes = load_official_scenes(args.scenes_csv)
    device_counts, description_scenes = load_description_data(args.description_counts_csv, log_lines)
    manifest = build_manifest(official_scenes, description_scenes)

    n_no_official = sum(1 for _, row, _, _ in manifest if row is None)
    print(f"Manifest: {len(manifest)} base-scene runs "
          f"({len(official_scenes)} official, {n_no_official} with no official "
          f"annotation at all, using description data + defaults).")

    with open(args.out_jsonl, "w") as out_file:
        for scene_id, official_row, description_uav_ids, description_image_paths in manifest:
            run_args, has_official = derive_run_args(
                scene_id, official_row, description_uav_ids, device_counts)

            telemetry_csv = run_scene(args.ns3_root, scene_id, run_args, args.out_dir)
            telemetry = load_telemetry(telemetry_csv)
            telemetry = enrich_telemetry(telemetry)

            record = {
                "scene_id": scene_id,
                "official_annotation_found": has_official,
                "capture_duration_s": 15.0,
                "image_paths": find_images(args.image_dir, scene_id, description_image_paths),
                "run_args": run_args,
                "telemetry": telemetry,
            }
            out_file.write(json.dumps(record) + "\n")
            flag = "" if has_official else "  [NO OFFICIAL ANNOTATION - defaults used]"
            n_images = len(record["image_paths"])
            print(f"[ok] {scene_id}: uav1_devices={run_args['uav1Devices']} "
                  f"uav2_devices={run_args['uav2Devices']} "
                  f"event1to2={run_args['event1to2']} event2to1={run_args['event2to1']} "
                  f"({n_images} image variant(s) attached){flag}")

    with open(args.log_file, "w") as f:
        f.write(f"{len(log_lines)} notes:\n\n")
        f.write("\n".join(log_lines))
    print(f"{len(log_lines)} reconciliation notes written to {args.log_file}")


if __name__ == "__main__":
    main()
