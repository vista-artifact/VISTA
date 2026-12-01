"""
parse_wrong_descriptions.py

Step 1 of the FORGED-telemetry pipeline.

Extracts device counts from AirCop.csv's `description_wrong` column
(the deliberately wrong caption), using EXACTLY the same regex rules
and weights as parse_scene_descriptions.py. It imports that module
rather than copying it, so genuine and forged counts can never drift
apart in method: the only difference between the two pipelines is
which caption is read.

parse_scene_descriptions.py itself is left untouched, so its
"never use description_wrong" safeguard still protects the genuine
pipeline.

Output has the same columns as scene_device_counts.csv, so it can be
fed directly to run_real2_dataset.py via --description-counts-csv,
plus three diagnostic columns:
    device_count_correct_parsed : count parsed from description_correct
    device_count_delta          : wrong - correct
    count_lie_detected          : True if the two counts differ

Rows are SKIPPED (and logged) when description generation failed
(description_correct == "ERROR") or description_wrong is empty.
event_text and approximate_time are left blank on purpose: in
AirCop.csv they are derived from the CORRECT caption, so copying
them here would leak genuine information into the forged set.

Usage (from the release root; imports code/parse_scene_descriptions.py):
    python dataset/GenerateWrongTelemetry/parse_wrong_descriptions.py \
        dataset/ImagesDescriptions/AirCop.csv --only-group Real_2_UAVs \
        --out-csv dataset/GenerateWrongTelemetry/real_test_wrong/scene_device_counts_wrong_real.csv \
        --log-file dataset/GenerateWrongTelemetry/real_test_wrong/device_count_log_wrong_real.txt
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
import parse_scene_descriptions as psd  # noqa: E402

FIELDNAMES = [
    "image_path", "scene_id", "scene_variant_id", "variant", "uav_id",
    "people_count", "house_count", "regular_vehicle_count",
    "emergency_vehicle_count", "visible_device_count",
    "invisible_device_count", "device_count",
    "event_text", "approximate_time",
    "device_count_correct_parsed", "device_count_delta", "count_lie_detected",
]


def weighted_devices(totals, args):
    return (
        totals["people"]
        + args.houses_to_devices * totals["house"]
        + args.vehicles_to_devices * totals["regular_vehicle"]
        + args.emergency_to_devices * totals["emergency_vehicle"]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("descriptions_csv")
    parser.add_argument("--out-csv", default="scene_device_counts_wrong.csv")
    parser.add_argument("--log-file", default="device_count_log_wrong.txt")
    # Defaults MUST match the ones used for the genuine Real-2 run:
    # people 1 (fixed in the formula), house 7, vehicle 3, emergency 10.
    parser.add_argument("--houses-to-devices", type=int, default=7)
    parser.add_argument("--vehicles-to-devices", type=int, default=3)
    parser.add_argument("--emergency-to-devices", type=int, default=10)
    parser.add_argument("--invisible-devices", type=int, default=4)
    parser.add_argument("--only-group", default=None,
                        help="Keep only image paths containing this text, "
                             "e.g. Real_2_UAVs. Default: all rows.")
    args = parser.parse_args()

    rows_out, log_lines = [], []
    n_skipped = n_lie = 0

    with open(args.descriptions_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prefix = f"line {reader.line_num}"
            image_path = row.get("image_path", "")
            if args.only_group and args.only_group not in image_path:
                continue

            correct = (row.get("description_correct") or "").strip()
            wrong = (row.get("description_wrong") or "").strip()
            if correct == "ERROR" or not wrong:
                n_skipped += 1
                log_lines.append(f"{prefix}: SKIPPED - generation error or empty "
                                 f"description_wrong ({image_path})")
                continue

            scene_id, uav_id, variant = psd.parse_path(image_path)
            if not scene_id:
                log_lines.append(f"{prefix}: could not extract scene_id/uav_id "
                                 f"from path ({image_path})")

            totals = psd.extract_counts(wrong, prefix + " [wrong]", log_lines)
            # Parse the correct caption too, for diagnostics only. Its parser
            # notes go to a scratch list so the log stays about the wrong one.
            correct_totals = psd.extract_counts(correct, prefix, [])

            invisible = args.invisible_devices if scene_id else 0
            visible = weighted_devices(totals, args)
            devices = visible + invisible
            devices_correct = weighted_devices(correct_totals, args) + invisible
            delta = devices - devices_correct
            if delta != 0:
                n_lie += 1

            rows_out.append({
                "image_path": image_path,
                "scene_id": scene_id,
                "scene_variant_id": f"{scene_id}-{variant}" if variant else scene_id,
                "variant": variant,
                "uav_id": uav_id,
                "people_count": totals["people"],
                "house_count": totals["house"],
                "regular_vehicle_count": totals["regular_vehicle"],
                "emergency_vehicle_count": totals["emergency_vehicle"],
                "visible_device_count": visible,
                "invisible_device_count": invisible,
                "device_count": devices,
                "event_text": "",
                "approximate_time": "",
                "device_count_correct_parsed": devices_correct,
                "device_count_delta": delta,
                "count_lie_detected": delta != 0,
            })

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows_out)

    with open(args.log_file, "w", encoding="utf-8") as f:
        f.write(f"Processed {len(rows_out)} rows, skipped {n_skipped}.\n\n")
        f.write("\n".join(log_lines))

    print(f"Wrote {len(rows_out)} rows to {args.out_csv} (skipped {n_skipped})")
    print(f"Rows whose wrong caption changes the device count: {n_lie}/{len(rows_out)}")
    print(f"Parser notes: {args.log_file}")


if __name__ == "__main__":
    main()



