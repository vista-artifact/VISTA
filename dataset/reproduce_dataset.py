"""
Rebuilds the released dataset files from the ns-3 telemetry and the image descriptions, and checks
every output against the released file (CPU, about a minute; needs pandas and numpy).

    python dataset/reproduce_dataset.py

Runs, in a temporary copy of dataset/ (the released files are never modified):
    1. TelemetryData/Split_telemetry_andMerge_{REAL,Sim3,Sim5}.py   per-run ns-3 CSVs -> combined_*_telemetry.csv
    2. Telemetry_to_Text/Text_Template.py                           telemetry -> T_text, per subset
    3. Telemetry_to_Text/Merge_Text_Description.py                  + descriptions -> AirCop_Text_Telemetry.csv
    4. GenerateWrongTelemetry/parse_wrong_descriptions.py           wrong descriptions -> fabricated device counts
       GenerateWrongTelemetry/flatten_real2_telemetry.py            fabricated ns-3 runs -> one row per UAV
    5. build_scene_splits.py                                        scene-level split -> SceneSplit/
    6. code/clean_splits.py                                         parser-error cleaning -> splits_clean/
Not re-run: the descriptions (Anthropic API, ImagesDescriptions/Generate_descriptions.py) and the ns-3
simulations (TelemetryData/*/run_*.py, which need ns-3); their outputs are the inputs here.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, "dataset")
CODE_MODULES = ["parse_scene_descriptions.py", "vista_account.py", "clean_splits.py"]
results = []


def run(args, cwd):
    out = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"FAILED: {' '.join(args)}\n{out.stdout}\n{out.stderr}")


def same_bytes(new, rel):
    with open(new, "rb") as a, open(os.path.join(REL, rel), "rb") as b:
        return a.read().replace(b"\r\n", b"\n") == b.read().replace(b"\r\n", b"\n")


def same_rows(new, rel, keys=None):
    a, b = pd.read_csv(new), pd.read_csv(os.path.join(REL, rel))
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    if keys:
        a, b = (d.sort_values(keys).reset_index(drop=True) for d in (a, b))
    return a.equals(b)


def check(name, ok):
    results.append((name, ok))
    print(f"[{'OK  ' if ok else 'DIFF'}] {name}", flush=True)


with tempfile.TemporaryDirectory() as tmp:
    ds = os.path.join(tmp, "dataset")
    shutil.copytree(REL, ds, ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(os.path.join(tmp, "code"))
    for m in CODE_MODULES:
        shutil.copy2(os.path.join(ROOT, "code", m), os.path.join(tmp, "code", m))

    # 1. ns-3 runs -> one row per (scene, UAV)
    for tag, out in [("REAL", "combined_real2uav_telemetry.csv"), ("Sim3", "combined_Sim3uav_telemetry.csv"),
                     ("Sim5", "combined_Sim5uav_telemetry.csv")]:
        os.remove(os.path.join(ds, "TelemetryData", out))
        run([f"TelemetryData/Split_telemetry_andMerge_{tag}.py"], ds)
        check(f"TelemetryData/{out}", same_rows(os.path.join(ds, "TelemetryData", out), f"TelemetryData/{out}",
                                                keys=["source_file", "uav_id"]))

    # 2. telemetry -> text;  3. merge with the descriptions -> AirCop_Text_Telemetry.csv
    for src, out in [("combined_real2uav_telemetry.csv", "real2_text.csv"),
                     ("combined_Sim3uav_telemetry.csv", "Sim3_text.csv"),
                     ("combined_Sim5uav_telemetry.csv", "Sim5_text.csv")]:
        run(["Telemetry_to_Text/Text_Template.py", f"TelemetryData/{src}", f"Telemetry_to_Text/{out}"], ds)
    os.remove(os.path.join(ds, "AirCop_Text_Telemetry.csv"))
    run(["Telemetry_to_Text/Merge_Text_Description.py"], ds)
    check("AirCop_Text_Telemetry.csv", same_rows(os.path.join(ds, "AirCop_Text_Telemetry.csv"),
                                                 "AirCop_Text_Telemetry.csv"))

    # 4. fabricated telemetry (L1): device counts from the wrong descriptions, flattened ns-3 runs
    wrong = "GenerateWrongTelemetry/real_test_wrong"
    run(["GenerateWrongTelemetry/parse_wrong_descriptions.py", "ImagesDescriptions/AirCop.csv",
         "--only-group", "Real_2_UAVs", "--out-csv", f"{tmp}/wrong_real.csv", "--log-file", f"{tmp}/wrong_real.txt"], ds)
    check(f"{wrong}/scene_device_counts_wrong_real.csv",
          same_rows(f"{tmp}/wrong_real.csv", f"{wrong}/scene_device_counts_wrong_real.csv"))
    test_paths = set(pd.read_csv(os.path.join(REL, "SceneSplit/AirCop_Text_Telemetry_test.csv")).image_path)
    sub = pd.read_csv(f"{tmp}/wrong_real.csv")
    sub[sub.image_path.isin(test_paths)].to_csv(f"{tmp}/wrong_test.csv", index=False)
    check(f"{wrong}/scene_device_counts_wrong_test.csv (Real test images)",
          same_rows(f"{tmp}/wrong_test.csv", f"{wrong}/scene_device_counts_wrong_test.csv"))
    out = "GenerateWrongTelemetry/combined_real2uav_telemetry_wrong_test.csv"
    os.remove(os.path.join(ds, out))
    run(["GenerateWrongTelemetry/flatten_real2_telemetry.py", "GenerateWrongTelemetry/real2_runs_wrong_test", out], ds)
    check(out, same_rows(os.path.join(ds, out), out, keys=["source_file", "uav_id"]))

    # 5. scene-level split;  6. cleaning
    shutil.rmtree(os.path.join(ds, "SceneSplit"))
    run(["build_scene_splits.py"], ds)
    for f in ["AirCop_Text_Telemetry_train.csv", "AirCop_Text_Telemetry_val.csv",
              "AirCop_Text_Telemetry_test.csv", "split_manifest.csv"]:
        check(f"SceneSplit/{f}", same_bytes(os.path.join(ds, "SceneSplit", f), f"SceneSplit/{f}"))
    work = os.path.join(tmp, "clean")
    os.makedirs(work)
    for s in ("train", "val", "test"):
        shutil.copy2(os.path.join(ds, "SceneSplit", f"AirCop_Text_Telemetry_{s}.csv"),
                     os.path.join(work, f"AirCop_Text_Telemetry_{s}_before_clean.csv"))
    run([os.path.join(tmp, "code", "clean_splits.py")], work)
    for f in ["AirCop_Text_Telemetry_train.csv", "AirCop_Text_Telemetry_val.csv",
              "AirCop_Text_Telemetry_test.csv", "removed_parser_errors.csv"]:
        check(f"splits_clean/{f}", same_bytes(os.path.join(work, f), f"splits_clean/{f}"))

n_bad = sum(not ok for _, ok in results)
print(f"\n{len(results) - n_bad} of {len(results)} released files reproduced"
      + ("" if n_bad == 0 else f"; {n_bad} differ"))
sys.exit(1 if n_bad else 0)
