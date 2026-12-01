"""
flatten_real2_telemetry.py

Turns the per-scene ns-3 CSVs written by real2_telemetry_capture.cc
(one wide row per scene, uav1_* / uav2_* side by side) into one long
CSV with one row per UAV per scene, the format telemetry_to_text.py
expects.

Same logic as TelemetryData/Split_telemetry_andMerge_REAL.py, parameterised,
so the same code flattens the genuine and the fabricated runs. Files are
processed in sorted order, and only *_real2_telemetry.csv files are read.

Column names (ev_tx_*) are kept identical to the genuine flattener on
purpose: genuine and forged text must come out of identical code.

Usage:
    python dataset/GenerateWrongTelemetry/flatten_real2_telemetry.py \
        dataset/GenerateWrongTelemetry/real2_runs_wrong_test \
        dataset/GenerateWrongTelemetry/combined_real2uav_telemetry_wrong_test.csv
"""
import glob
import os
import sys

import pandas as pd

UAV_METRICS = [
    "active", "device_count", "altitude_m", "avg_slant_dist_m",
    "injected_load_kbps", "rx_throughput_kbps", "avg_e2e_delay_ms", "pkt_loss_rate",
]
EV_OUT = ["ev_tx_kbps", "ev_tx_delay_ms", "ev_tx_loss"]


def flatten_one(df, uav, other, source_file):
    cols = (["scene"] + [f"uav{uav}_{m}" for m in UAV_METRICS]
            + [f"ev_{uav}to{other}_rx_kbps",
               f"ev_{uav}to{other}_avg_e2e_delay_ms",
               f"ev_{uav}to{other}_loss_rate"])
    out = df[cols].copy()
    out.columns = ["scene"] + UAV_METRICS + EV_OUT
    out["uav_id"] = uav
    out["source_file"] = source_file
    return out


def main(input_folder, output_file):
    files = sorted(glob.glob(os.path.join(input_folder, "*_real2_telemetry.csv")))
    print(f"Found {len(files)} files in {input_folder}")

    frames, n_failed = [], 0
    for path in files:
        try:
            df = pd.read_csv(path)
            name = os.path.basename(path)
            frames.append(flatten_one(df, 1, 2, name))
            frames.append(flatten_one(df, 2, 1, name))
        except Exception as e:  # report, keep going
            n_failed += 1
            print(f"Error processing {path}: {e}")

    if not frames:
        print("No CSV files were processed.")
        sys.exit(1)

    final = pd.concat(frames, ignore_index=True)
    final = final[["scene", "source_file", "uav_id"] + UAV_METRICS + EV_OUT]
    final.to_csv(output_file, index=False)
    print(f"Saved {output_file}: {len(final)} rows ({n_failed} files failed)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])