# AirCopBench-Telemetry

Every UAV image of [AirCopBench](https://huggingface.co/datasets/EasonFan/AirCopBench) (2,527 views:
Real-2, a real-world subset with 2 UAVs; Sim-3 and Sim-5, simulated subsets with 3 and 5 UAVs) paired
with:

- a **reference description** of the scene and a deliberately **wrong description** of the same scene,
- the **network telemetry** the UAV would report for that scene, simulated in ns-3 from the number of
  ground devices the description implies,
- the telemetry rendered as a fixed-form **sentence T_text**, the input of VISTA's checks,
- **fabricated telemetry** (L1 forgery) for the Real-2 test scenes, simulated from the wrong description,
- a **scene-level train / val / test split**, with each image's co-observer (another UAV of the same scene).

Images are not redistributed: download them from Hugging Face
(`python dataset/ImagesDescriptions/AirCopDownload.py`). Only the test images are needed to evaluate;
they are listed in [`test_images.txt`](test_images.txt).

## Files

| File | Rows | Contents |
|---|---|---|
| `splits_clean/AirCop_Text_Telemetry_{train,val,test}.csv` | 1,430 / 316 / 373 | **the split every experiment reads** |
| `splits_clean/removed_parser_errors.csv` | 408 | rows removed by the cleaning step, with the reason |
| `SceneSplit/AirCop_Text_Telemetry_{train,val,test}.csv` | 1,713 / 374 / 440 | the same split before cleaning (co-observer lookup) |
| `SceneSplit/split_manifest.csv` | 2,527 | image, subset, scene key, split |
| `AirCop_Text_Telemetry.csv` | 2,527 | every image: descriptions, event, time of day, telemetry sentence |
| `deployed_captions/shard{0-3}of4.csv` | 2,527 | the account the deployed Stage 1 writes for every image, and the estimated tier |
| `ImagesDescriptions/AirCop.csv` | 2,527 | the descriptions as generated (step 1) |
| `TelemetryData/combined_*_telemetry.csv` | 440 / 618 / 245 | ns-3 telemetry, one row per (scene, UAV), per subset |
| `TelemetryData/{Real,Sim3,Sim5}/` | | ns-3 scenarios (`*.cc`), run scripts, scene lists, per-run outputs and logs |
| `GenerateWrongTelemetry/` | | fabricated telemetry of the Real-2 test scenes: counts, ns-3 runs, flattened table |

Columns of the split files: `image_path`, `group` (subset), `scene_key`, `description_correct`
(reference), `description_wrong`, `event`, `approximate_time`, `telemetry_scene`, `telemetry_uav_id`,
`telemetry_text` (genuine T_text), `telemetry_text_wrong` (fabricated T_text, Real-2 test rows only),
`other_uav_ids` and `next_drone_scene_description` (the co-observer and its reference description).

## How it is built

```
images ─(1) descriptions ─(2) device count ─(3) ns-3 telemetry ─(4) one row per UAV ─(5) T_text ─(6) merge
                                                                                                    │
       wrong description ─(7) device count ─ ns-3 ─ fabricated T_text (Real-2 test) ────────────────┤
                                                                                                    ▼
                                                     (8) scene-level split ─(9) cleaning ─► splits_clean/
```

1. **Descriptions** (`ImagesDescriptions/Generate_descriptions.py`). One call per image to the Anthropic
   API (`claude-sonnet-4-6`), which returns a reference description, a wrong description of the same
   scene (lying only about counts, density, time, emergency vehicles, activity, or event), an event
   label and the time of day. The prompts are in the script.
2. **Device count** (`code/parse_scene_descriptions.py`). A rule-based parser reads the counts of
   people, houses, regular vehicles and emergency vehicles in the reference description, and the
   device model turns them into the number of ground devices:

   devices = 4 + people + 7 · houses + w_v · regular vehicles + w_e · emergency vehicles,

   with (w_v, w_e) = (3, 10) for Real-2 and Sim-5 and (1, 3) for Sim-3 (`code/vista_account.py`). The
   weights are modelling assumptions, not measured device densities.
3. **Telemetry** (`TelemetryData/{Real,Sim3,Sim5}/`, ns-3). Star topology: each UAV is the one-hop sink
   of the devices in its own image, placed uniformly on the ground disc its camera sees. Friis path loss
   at 3.3 GHz, 802.11g ad-hoc MAC, 20 dBm, each device a 64 kbps UDP source with 1 kB packets, 15 s per
   run. Real-2 adds the UAV-to-UAV collaboration-event flow flagged in the AirCopBench annotations (the
   "emergency channel" of the telemetry sentence). UAV altitudes come from the subsets (Real-2: altitude
   tier per scene in `Real/real2_scenes.csv`; Sim-3: EmbodiedCity scene files; Sim-5: file names). The
   UAV separation (Real-2), the camera field of view (Real-2, Sim-3) and the device rate are assumptions,
   marked as such in the `.cc` files.
4. **One row per UAV** (`TelemetryData/Split_telemetry_andMerge_{REAL,Sim3,Sim5}.py`).
5. **Telemetry sentence** (`Telemetry_to_Text/Text_Template.py`), a deterministic template:
   `UAV1 at 100 m reports low density, 25 active connections, sparse, isolated presence of individuals or
   vehicles. Active emergency-vehicle transmission detected, low-latency delivery, no packet loss on the
   emergency channel. Link state is severe degradation, 33.4% loss, 129.0 of 1600.0 kbps delivered.`
   Density tiers: minimal 0-4, low 5-32, moderate 33-77, high 78-131, extreme 132+ devices, the quintiles
   of the device counts of the three subsets (1,303 rows). Loss tiers: < 5%, 5-20%, 20-50%, ≥ 50%. The
   emergency clause exists for Real-2 only.
6. **Merge** (`Telemetry_to_Text/Merge_Text_Description.py`) joins each image with the telemetry of its
   scene and UAV, writing `AirCop_Text_Telemetry.csv`. Real-2: exact match by capture and UAV. Sim-3:
   by device-count configuration, exact for 349 of 512 frames, otherwise the nearest configuration (scene
   007 has no telemetry). Sim-5: exact, from the device counts of the CoPerception-UAVs annotations
   (`TelemetryData/Sim5/Sim5_scene_device_counts.csv`).
7. **Fabricated telemetry (L1)** (`GenerateWrongTelemetry/`). The wrong description is parsed with the
   same rules and weights (`parse_wrong_descriptions.py` → `real_test_wrong/scene_device_counts_wrong_*.csv`),
   ns-3 is re-run with those counts for the 54 Real-2 test scenes (`real_test_wrong/real2_scenes_test.csv`
   → `real2_runs_wrong_test/`), and the runs are flattened (`flatten_real2_telemetry.py`) and rendered
   with the same template. Genuine and fabricated telemetry come out of identical code.
8. **Scene-level split** (`build_scene_splits.py` → `SceneSplit/`). All views of a moment (other UAVs,
   `-loss` / `-noise` copies) stay in one split. The Real-2 scenes with fabricated telemetry form the
   Real-2 test set; the other Real-2 scenes go to train / val; Sim-3 and Sim-5 scenes are split 70 / 15 / 15
   (seed 42). The co-observer of an image is the lowest-numbered other UAV of its scene, undegraded image
   first.
9. **Cleaning** (`code/clean_splits.py` → `splits_clean/`). The parser of step 2 misses some written counts
   (an "and" between number and noun, number words, a broken en dash). Each reference description is
   re-parsed with these cases fixed, and the row is dropped when its density tier changes: 408 of 2,527
   rows, from all splits alike.

`deployed_captions/` is written by `code/caption_splits.py` (the deployed density estimator and captioner).

## Rebuild and check

```bash
python dataset/reproduce_dataset.py
```

re-runs steps 4 to 9 from the released ns-3 outputs and descriptions in a temporary folder and compares
every output with the released file (CPU, about a minute; needs pandas and numpy). Steps 1 and 3 are not
re-run: they need the Anthropic API and ns-3. The ns-3 scenarios and their run scripts are in
`TelemetryData/` (each `.cc` file states how to run it); the per-run outputs and logs are released.

## Limitations

- The telemetry is simulated, not measured: free-space propagation, static nodes, no interference beyond
  thermal noise, and the stated assumptions above.
- Device counts come from generated descriptions through a rule-based parser and an assumed device model,
  not from annotations (except Sim-5); cleaning removes the parser misses it knows of.
- Sim-3 matches telemetry by device-count configuration, so 163 of 512 frames carry the telemetry of the
  nearest configuration rather than an exact one.
