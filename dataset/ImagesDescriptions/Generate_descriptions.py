"""
AirCopBench VLM Description Generator
--------------------------------------
For each image in the dataset, calls Claude's vision API to produce:
  - description_correct : accurate description of the image
  - description_wrong   : deliberately incorrect / misleading description
  - event               : detected event label, or null
  - approximate_time    : estimated time of day, or null

Output: descriptions.csv  (image_path | description_correct | description_wrong | event | approximate_time)

Usage:
    pip install anthropic tqdm
    export ANTHROPIC_API_KEY="sk-..."
    python generate_descriptions.py
"""

import os
import csv
import json
import base64
import time
from pathlib import Path

import anthropic
from tqdm import tqdm

# ─── Config ──────────────────────────────────────────────────────────────────

DATASET_DIR = "./AirCopBench_Data"
OUTPUT_CSV  = "./descriptions.csv"
MODEL       = "claude-sonnet-4-6"          # Vision-capable model
MAX_TOKENS  = 1024
RETRY_LIMIT = 3
RETRY_DELAY = 10                            # seconds between retries

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

SYSTEM_PROMPT = """You are a drone telemetry vision analyst. You analyze aerial images with high precision.
You always respond with valid JSON only — no markdown, no extra text.

Return exactly this structure:
{
  "description_correct":  "<accurate description>",
  "description_wrong":    "<plausible but wrong description>",
  "event":                "<event label or null>",
  "approximate_time":     "<time of day or null>"
}

Rules for description_correct:
- Start with the general scene (urban area, highway, parking lot, intersection, etc.)
- Count and report EXACTLY: number of people, cars, trucks, motorcycles, ambulances, police cars, fire trucks, or any emergency vehicles visible
- Use precise density words: deserted, sparse, moderately busy, crowded, packed
- Describe people activity: walking, running, standing, gathering
- Note buildings: type, condition, approximate count
- Note time-of-day cues: lighting, shadows, artificial lights on/off
- EVENT DETECTION: if visual cues suggest a specific event, name it explicitly. Examples:
    * Disaster: earthquake (rubble, collapsed structures, dust clouds), flood (submerged streets, water lines), fire (smoke, flames, burnt areas), accident (crashed vehicles, debris on road)
    * Civil: protest/demonstration (dense crowd moving together, banners), riot (fire, scattered crowd, police line)
    * Cultural: festival (decorations, stage, dense joyful crowd), market (stalls, goods, dense foot traffic), sports event (stadium crowd, field markings)
    * Emergency response: active rescue operation (emergency vehicles clustered, stretchers, triage zones)
    * If no event is detectable, explicitly state: "No specific event detected."

Rules for description_wrong:
- Describe the SAME scene, SAME location, SAME general setting — do NOT invent a completely different place
- Lie ONLY about: counts (people, cars, vehicles), crowd density, time of day, presence or absence of emergency vehicles, activity of people, and EVENT TYPE or SEVERITY
- Event lies must be plausible substitutions: e.g. call a festival a protest, call a minor traffic accident a multi-vehicle disaster, say "no event detected" when there clearly is one, or invent a flood in a dry scene
- The lies must be plausible but clearly wrong (e.g. say 47 people when there are 3, say the street is packed when it is empty, say it is night when it is daytime, invent an ambulance that is not there, say people are running when they are standing still)
- Keep all other details (building types, road layout, general geography) identical to the correct description
- The wrong description must read naturally — it should sound like a real report, just with wrong crowd/vehicle/time/event data

Rules for event field:
- Set to a short label only: e.g. "earthquake", "festival", "flood", "protest", "road accident", "fire", "market", "sports event", "emergency response", "riot"
- Derive strictly from description_correct — never from description_wrong
- Set to JSON null if no event is detected

Rules for approximate_time field:
- Set to one of: "dawn", "morning", "midday", "afternoon", "dusk", "night"
- Infer from lighting, shadows, artificial lights, sun position visible in the image
- Set to JSON null if time of day cannot be determined"""

USER_PROMPT = ("Analyze this aerial/drone image. Return a JSON object with four fields: "
               "'description_correct' (precise, accurate telemetry-style report focusing on "
               "people count, vehicle count, emergency vehicles, buildings, crowd density, "
               "time-of-day cues, and any detectable event such as a disaster, festival, protest, "
               "accident, or emergency response), 'description_wrong' (same scene but with "
               "deliberately wrong counts, density, time, emergency vehicle details, and event type "
               "or severity), 'event' (short event label derived from description_correct, or null), "
               "and 'approximate_time' (time of day derived from description_correct, or null).")

# ─── Helpers ─────────────────────────────────────────────────────────────────

def find_images(root: str) -> list[Path]:
    """Recursively find all image files under root."""
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(Path(dirpath) / fname)
    return sorted(paths)


def load_processed(csv_path: str) -> set[str]:
    """Return set of image paths already written to the CSV (for resume support)."""
    processed = set()
    if Path(csv_path).exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed.add(row["image_path"])
    return processed


def encode_image(path: Path) -> tuple[str, str]:
    """Return (base64_data, media_type) for a given image path."""
    ext = path.suffix.lower()
    media_type_map = {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".webp": "image/webp",
        ".gif":  "image/gif",
    }
    media_type = media_type_map.get(ext, "image/jpeg")
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return data, media_type


def call_claude(client: anthropic.Anthropic, image_path: Path) -> dict:
    """
    Call Claude vision API and return parsed JSON with
    'description_correct' and 'description_wrong' keys.
    Retries up to RETRY_LIMIT times on transient errors.
    """
    img_data, media_type = encode_image(image_path)

    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": img_data,
                                },
                            },
                            {"type": "text", "text": USER_PROMPT},
                        ],
                    }
                ],
            )

            raw_text = response.content[0].text.strip()

            # Strip accidental markdown fences
            if raw_text.startswith("```"):
                raw_text = raw_text.split("```")[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]
                raw_text = raw_text.strip()

            parsed = json.loads(raw_text)

            # Validate expected keys
            required_keys = {"description_correct", "description_wrong", "event", "approximate_time"}
            missing = required_keys - parsed.keys()
            if missing:
                raise ValueError(f"Missing keys in response: {missing}")

            return parsed

        except (anthropic.RateLimitError, anthropic.APIStatusError) as e:
            if attempt < RETRY_LIMIT:
                wait = RETRY_DELAY * attempt
                print(f"\n  ⚠ API error ({e}). Retrying in {wait}s…")
                time.sleep(wait)
            else:
                raise

        except json.JSONDecodeError as e:
            if attempt < RETRY_LIMIT:
                print(f"\n  ⚠ JSON parse error. Retrying… ({e})")
                time.sleep(RETRY_DELAY)
            else:
                raise


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    # ⚠ WARNING: Do not commit this file to Git with a real key inside.
    api_key = "sk-ant-YOUR-KEY-HERE"   # ← paste your key here

    client = anthropic.Anthropic(api_key=api_key)

    # Discover images
    all_images = find_images(DATASET_DIR)
    if not all_images:
        print(f"No images found under {DATASET_DIR!r}. Check the path.")
        return
    print(f"Found {len(all_images)} images in {DATASET_DIR!r}")

    # Resume: skip already-processed images
    processed = load_processed(OUTPUT_CSV)
    remaining = [p for p in all_images if str(p) not in processed]
    print(f"Already processed : {len(processed)}")
    print(f"Remaining         : {len(remaining)}\n")

    # Open CSV in append mode
    csv_exists = Path(OUTPUT_CSV).exists()
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)

        # Write header only for new files
        if not csv_exists or len(processed) == 0:
            writer.writerow(["image_path", "description_correct", "description_wrong", "event", "approximate_time"])

        for img_path in tqdm(remaining, unit="img", desc="Generating"):
            try:
                result = call_claude(client, img_path)
                writer.writerow([
                    str(img_path),
                    result["description_correct"],
                    result["description_wrong"],
                    result["event"],
                    result["approximate_time"],
                ])
                csvfile.flush()   # Persist after every row

            except Exception as e:
                tqdm.write(f"  ✗ FAILED {img_path.name}: {e}")
                writer.writerow([str(img_path), "ERROR", str(e), None, None])
                csvfile.flush()

    print(f"\n✓ Done! Results saved to {OUTPUT_CSV!r}")


if __name__ == "__main__":
    main()