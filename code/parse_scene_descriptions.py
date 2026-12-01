"""
Extract an approximate connected-device count from free-text scene
descriptions, for AirCopBench real-world (2-UAV) scenes.

Reads a CSV with columns: image_path, description_correct,
description_wrong, event, approximate_time. Only description_correct
is used. description_wrong is a distractor caption for a separate
task and must never feed a simulation parameter.

Device count rule (a stated MODELING CHOICE, not an extracted fact):
    devices = people_count
            + HOUSES_TO_DEVICES     * house_count
            + VEHICLES_TO_DEVICES   * regular_vehicle_count
            + EMERGENCY_TO_DEVICES  * emergency_vehicle_count

Regular vehicles (car/van/truck/bus/sedan) default to 1 device each
(a telematics/infotainment unit). Emergency vehicles (ambulance, fire
truck, police car) default to 3, reflecting onboard radio/telemetry
equipment plus multiple responders' personal devices. Both defaults
are explicit assumptions, not derived from any source, and are
command-line overridable.

Two parsing fixes versus a naive "exactly/approximately N" search:
  1. The quantifier word is now OPTIONAL, because this caption style
     also writes bare counts ("1 red fire truck is visible", with no
     "exactly" or "approximately"). Every match without an explicit
     qualifier is logged separately, since it is lower-confidence
     than an explicit "exactly"/"approximately" phrase.
  2. A small ordinal pattern ("a second red vehicle") adds +1 to the
     matching category, also logged, since "second" means "one more
     of this kind", not a count of 2.

"Emergency" vehicle nouns are checked before generic vehicle nouns in
the alternation, so "fire truck" is classified as emergency rather
than falling through to the generic "truck" pattern.

Also extracts scene_id and uav_id from image_path (handles both
forward and back slashes, and suffixes like "-loss"), so this output
can be merged with real2_scenes.csv from parse_real2_annotations.py
on (scene_id, uav_id).

Usage:
    python3 parse_scene_descriptions.py scene_descriptions.csv \
        --out-csv scene_device_counts.csv --log-file device_count_log.txt \
        --houses-to-devices 7 --vehicles-to-devices 1 --emergency-to-devices 3
"""
import argparse
import csv
import math
import re

PEOPLE_NOUNS = (
    r"(?:pedestrians?|people|persons?|crowd|individuals?|"
    r"(?:human\s+)?figures?|humans?|cyclists?|riders?|"
    r"workers?|joggers?|runners?|commuters?|occupants?)"
)
HOUSE_NOUNS = (
    r"(?:houses?|buildings?|residences?|residential\s+buildings?|apartments?|"
    r"skyscrapers?|towers?|blocks?|structures?)"
)
EMERGENCY_VEHICLE_NOUNS = (
    r"(?:ambulances?|fire\s+trucks?|fire\s+engines?|"
    r"police\s+(?:cars?|vehicles?)|patrol\s+cars?|emergency\s+vehicles?)"
)
REGULAR_VEHICLE_NOUNS = (
    r"(?:cars?|(?:ground\s+)?vehicles?|trucks?|vans?|buses?|sedans?|"
    r"motorcycles?|su[v]s?|scooters?|private\s+cars?|white\s+sedans?)"
)

# Order matters: emergency before generic vehicles so "fire truck"
# is not captured by the "truck" branch first.
ALL_NOUNS = "|".join([
    EMERGENCY_VEHICLE_NOUNS,
    PEOPLE_NOUNS,
    HOUSE_NOUNS,
    REGULAR_VEHICLE_NOUNS,
])

# Quantifier group extended to cover the full vocabulary seen in data:
# "exactly", "approximately", "around", "about", "nearly", "roughly",
# "at least", "up to" -- all appear in real descriptions.
QUANTIFIER = (
    r"(?:exactly|approximately|around|about|nearly|roughly|"
    r"at\s+least|up\s+to)?"
)

QUANTITY_NEAR_NOUN = re.compile(
    r"\b" + QUANTIFIER + r"\s*"
    r"(\d+)(?:\s*[-\u2013]\s*(\d+))?"
    r"(?:[\s,]+(?!and\b)[a-zA-Z\-/]+){0,5}?[\s,]+"
    r"(" + ALL_NOUNS + r")",
    re.IGNORECASE,
)

ORDINAL_NOUN = re.compile(
    r"\b(?:a|an)\s+(second|third|fourth|fifth)\s+(?:[a-zA-Z/]+\s+){0,3}(" + ALL_NOUNS + ")",
    re.IGNORECASE,
)

# Two path formats exist in AirCop.csv:
#
# Real-world (MDMT):
#   .../Real_2_UAVs/.../23-00000001-UAV1.jpg
#   .../Real_2_UAVs/.../23-00000001-UAV1-loss.jpg
#
# Simulator format A (EmbodiedCity, 3-UAV):
#   .../Sim_3_UAVs/.../scene_001/UAV1/UAV1_frame_001.jpg
#
# Simulator format B (Coperception-UAV 5-UAV, AeroCollab3D 6-UAV):
#   .../Sim_5_UAVs/.../3-40m-1623936157944367872-UAV1.png
#   scene_id derived as "<map>-<alt>" e.g. "3-40m"
#
# REAL_RE:  group(1)=scene_id, group(2)=uav_id, group(3)=variant
# SIMA_RE:  group(1)=scene_id, group(2)=uav_id
# SIMB_RE:  group(1)=scene_id (map+alt), group(2)=uav_id
REAL_RE = re.compile(r"(\d+-\d+)-UAV(\d+)(-\w+)?\.\w+", re.IGNORECASE)
SIMA_RE = re.compile(r"[/\\]?(scene_\d+)[/\\]UAV(\d+)[/\\]", re.IGNORECASE)
SIMB_RE = re.compile(r"(\d+-\d+m)-\d+-UAV(\d+)\.\w+", re.IGNORECASE)
def parse_path(image_path):
    """Returns (scene_id, uav_id, variant) for any known path format.
    Returns ('', '', '') if no pattern matches."""
    m = REAL_RE.search(image_path)
    if m:
        variant = (m.group(3) or "").lstrip("-")
        return m.group(1), m.group(2), variant
    m = SIMA_RE.search(image_path)
    if m:
        return m.group(1), m.group(2), ""
    m = SIMB_RE.search(image_path)
    if m:
        return m.group(1), m.group(2), ""
    return "", "", ""


def resolve_count(low, high):
    """Midpoint of a range, rounded half-up. A single number is returned as-is."""
    low = int(low)
    if high:
        high = int(high)
        return math.floor((low + high) / 2 + 0.5)
    return low


def classify(noun):
    noun = noun.lower()
    if re.fullmatch(EMERGENCY_VEHICLE_NOUNS, noun, re.IGNORECASE):
        return "emergency_vehicle"
    if re.fullmatch(PEOPLE_NOUNS, noun, re.IGNORECASE):
        return "people"
    if re.fullmatch(HOUSE_NOUNS, noun, re.IGNORECASE):
        return "house"
    return "regular_vehicle"


SENTENCE_SPLIT = re.compile(r"[.!?]")
EMERGENCY_CUE = re.compile(EMERGENCY_VEHICLE_NOUNS, re.IGNORECASE)


def get_sentence_spans(text):
    spans = []
    start = 0
    for m in SENTENCE_SPLIT.finditer(text):
        spans.append((start, m.end()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def find_sentence(spans, pos):
    for s, e in spans:
        if s <= pos < e:
            return s, e
    return (pos, pos)


def extract_counts(description, log_prefix, log_lines):
    """Returns a dict of category -> count, summed across the description.

    Two corrections are applied beyond a plain pattern match:
      - If a match classified as a generic vehicle falls in the same
        sentence as an emergency-vehicle cue word appearing later
        ("2-3 red vehicles consistent with fire trucks"), it is
        reclassified as emergency, since the sentence itself names
        the vehicle type even though the matched head noun was generic.
      - If a sentence contains more than one quantity match, this is
        logged as a possible double-count (e.g. a summary count
        immediately followed by an itemized breakdown of the same
        vehicles: "2 vehicles: 1 truck and 1 car" should be 2, not 4,
        but recognizing that pattern reliably is a language-
        understanding problem, not a regex one). This is NOT auto-
        corrected; it is flagged for manual review.
    """
    totals = {"people": 0, "house": 0, "regular_vehicle": 0, "emergency_vehicle": 0}
    any_match = False
    spans = get_sentence_spans(description)
    matches_per_sentence = {}

    for m in QUANTITY_NEAR_NOUN.finditer(description):
        # Group layout after refactor:
        #   group(1) = low count digit(s)
        #   group(2) = high count digit(s), if a range was written
        #   group(3) = matched noun
        low, high, noun = m.group(1), m.group(2), m.group(3)
        count = resolve_count(low, high)
        # Flag bare-number matches (no quantifier word preceding the digit).
        # The QUANTIFIER prefix is non-capturing, so check the text before
        # the match for a quantifier word rather than a capture group.
        preceding = description[max(0, m.start()-15):m.start()]
        has_qualifier = bool(re.search(
            r'\b(?:exactly|approximately|around|about|nearly|roughly|at\s+least|up\s+to)\s*$',
            preceding, re.IGNORECASE))
        category = classify(noun)

        sent_start, sent_end = find_sentence(spans, m.start())
        sentence_text = description[sent_start:sent_end]
        if category == "regular_vehicle" and EMERGENCY_CUE.search(sentence_text):
            log_lines.append(f"{log_prefix}: reclassified '{m.group(0).strip()}' as "
                              f"emergency_vehicle (sentence names an emergency vehicle type)")
            category = "emergency_vehicle"

        totals[category] += count
        any_match = True
        matches_per_sentence[sent_start] = matches_per_sentence.get(sent_start, 0) + 1
        if not has_qualifier:
            log_lines.append(f"{log_prefix}: bare-number match '{m.group(0).strip()}' "
                              f"-> {category} += {count} (no qualifier word)")

    for m in ORDINAL_NOUN.finditer(description):
        category = classify(m.group(2))
        totals[category] += 1
        any_match = True
        log_lines.append(f"{log_prefix}: ordinal match '{m.group(0).strip()}' "
                          f"-> {category} += 1")

    for sent_start, count in matches_per_sentence.items():
        if count > 1:
            sent_start2, sent_end2 = find_sentence(spans, sent_start)
            log_lines.append(f"{log_prefix}: POSSIBLE DOUBLE-COUNT - {count} quantity "
                              f"matches in one sentence, verify manually: "
                              f"'{description[sent_start2:sent_end2].strip()}'")

    if not any_match:
        log_lines.append(f"{log_prefix}: NO MATCH - no parseable quantity phrase found")

    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("descriptions_csv")
    parser.add_argument("--out-csv", default="scene_device_counts.csv")
    parser.add_argument("--log-file", default="device_count_log.txt")
    parser.add_argument("--houses-to-devices", type=int, default=7,
                         help="Devices assumed per house/building (modeling choice)")
    parser.add_argument("--vehicles-to-devices", type=int, default=1,
                         help="Devices assumed per regular vehicle (modeling choice)")
    parser.add_argument("--emergency-to-devices", type=int, default=3,
                         help="Devices assumed per emergency vehicle (modeling choice)")
    parser.add_argument("--invisible-devices", type=int, default=4,
                         help="Fixed baseline of non-visible infrastructure devices per UAV "
                              "per scene (e.g. fixed cameras, IoT sensors). Added to every "
                              "row with a valid parsed scene_id, regardless of visible count. "
                              "Rows where path parsing failed receive 0, since no UAV is "
                              "identified. Default: 4.")
    args = parser.parse_args()

    rows_out = []
    log_lines = []

    with open(args.descriptions_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # line_num counts physical lines read so far, including the
        # header; reader.line_num after reading one data row equals
        # the line number that row ENDED on. For typical single-line
        # rows (no embedded newlines inside a quoted field) this is
        # also the line that row STARTED on, which is what you'd look
        # for by line number in a text editor or Excel. If a field
        # contains an embedded newline, line_num will point to the
        # last physical line of that row, not the first; that mismatch
        # is rare for this CSV's format but worth knowing if a reported
        # line number doesn't look right.
        for row in reader:
            row_num = reader.line_num
            log_prefix = f"line {row_num}"

            image_path = row.get("image_path", "")
            desc = row.get("description_correct", "") or ""

            m = parse_path(image_path)
            scene_id, uav_id, variant = m
            scene_variant_id = f"{scene_id}-{variant}" if variant else scene_id
            if not scene_id:
                log_lines.append(f"{log_prefix}: could not extract scene_id/uav_id from path "
                                  f"(raw row: {row})")

            totals = extract_counts(desc, log_prefix, log_lines)
            # Visible devices: people + weighted building/vehicle counts.
            visible_devices = (
                totals["people"]
                + args.houses_to_devices * totals["house"]
                + args.vehicles_to_devices * totals["regular_vehicle"]
                + args.emergency_to_devices * totals["emergency_vehicle"]
            )
            # Invisible baseline: fixed infrastructure devices (cameras,
            # IoT sensors, etc.) present in every valid scene.
            # Added only when a UAV is identified; omitted for unparsed paths.
            invisible = args.invisible_devices if scene_id else 0
            devices = visible_devices + invisible

            rows_out.append({
                "image_path": image_path,
                "scene_id": scene_id,
                "scene_variant_id": scene_variant_id,
                "variant": variant,
                "uav_id": uav_id,
                "people_count": totals["people"],
                "house_count": totals["house"],
                "regular_vehicle_count": totals["regular_vehicle"],
                "emergency_vehicle_count": totals["emergency_vehicle"],
                "visible_device_count": visible_devices,
                "invisible_device_count": invisible,
                "device_count": devices,
                "event_text": row.get("event", ""),
                "approximate_time": row.get("approximate_time", ""),
            })

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_path", "scene_id", "scene_variant_id", "variant", "uav_id",
            "people_count", "house_count", "regular_vehicle_count",
            "emergency_vehicle_count", "visible_device_count",
            "invisible_device_count", "device_count",
            "event_text", "approximate_time"])
        writer.writeheader()
        writer.writerows(rows_out)

    with open(args.log_file, "w", encoding="utf-8") as f:
        f.write(f"Processed {len(rows_out)} rows.\n\n")
        f.write("\n".join(log_lines))

    print(f"Wrote {len(rows_out)} rows to {args.out_csv}")
    print(f"{len(log_lines)} parsing notes; see {args.log_file}")


if __name__ == "__main__":
    main()