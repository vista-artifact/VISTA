"""
Deterministic telemetry-to-text translation function g(T_raw) -> T_text.

Converts one telemetry row into a fixed-form natural-language description
for cross-referencing against a VLM's visual grounding of the same scene.

Design notes:
- Device-count bins are set at the quintiles of the pooled corpus
  (real2 + Sim3uav + Sim5uav, N=1303), not chosen arbitrarily.
- Packet-loss bins use fixed engineering tiers (0-5 / 5-20 / 20-50 / >50%),
  since loss is bounded and the tiers correspond to standard degrees of
  link degradation, unlike device count, which is unbounded and dataset-specific.
- The emergency-vehicle clause is included only when the source schema
  logs 'ev_tx_kbps'. The two simulated datasets do not log this field,
  so the clause is omitted for them rather than defaulted to "no emergency,"
  which the data does not support.
- device_count == 0 is handled as a distinct case. Loss and throughput
  are both 0 by construction when there is no traffic, and reporting
  "0% loss" in that case would misleadingly read as a healthy link.
- ev_tx_delay_ms and ev_tx_loss are folded into the positive-case
  emergency clause. Bins are set from the distribution of the 339 real2
  rows with ev_tx_kbps > 0 (delay: <=5 / 5-20 / >20 ms; loss: 0 / 0-5 /
  5-20 / >20%).
"""

import math


def _bin_ev_delay(ms):
    if ms <= 5.0:
        return "low-latency delivery"
    if ms <= 20.0:
        return "elevated delivery latency"
    return "high delivery latency"


def _bin_ev_loss(pct):
    if pct <= 0.0:
        return "no packet loss"
    if pct <= 5.0:
        return "minimal packet loss"
    if pct <= 20.0:
        return "moderate packet loss"
    return "severe packet loss"


_DEVICE_BINS = [
    (0, 4, "minimal density", "no discernible crowd or activity"),
    (5, 32, "low density", "sparse, isolated presence of individuals or vehicles"),
    (33, 77, "moderate density", "a localized gathering or moderate vehicular traffic"),
    (78, 131, "high density", "a dense crowd or heavy traffic accumulation"),
    (132, math.inf, "extreme density", "an extremely dense crowd, consistent with a mass gathering"),
]

_LOSS_BINS = [
    (0.0, 5.0, "nominal link state"),
    (5.0, 20.0, "moderate degradation"),
    (20.0, 50.0, "severe degradation"),
    (50.0, 100.0001, "critical degradation or link failure"),
]


def _bin_device_count(n):
    for lo, hi, label, phrase in _DEVICE_BINS:
        if lo <= n <= hi:
            return label, phrase
    return "extreme density", "an extremely dense crowd, consistent with a mass gathering"


def _bin_loss(pct):
    for lo, hi, label in _LOSS_BINS:
        if lo <= pct < hi:
            return label
    return "critical degradation or link failure"


def telemetry_to_text(row):
    """
    row: dict-like (pandas Series or dict) with at minimum:
        altitude_m, uav_id, device_count, injected_load_kbps, rx_throughput_kbps
    and exactly one of:
        pkt_loss_rate  (real-flight schema)
        true_loss_rate (simulated schema)
    ev_tx_kbps is optional; present only in the real-flight schema.
    """
    altitude = round(row["altitude_m"])
    uav_id = f"UAV{int(row['uav_id'])}"
    dev_count = int(row["device_count"])

    loss_frac = row["pkt_loss_rate"] if "pkt_loss_rate" in row else row["true_loss_rate"]
    loss_pct = round(float(loss_frac) * 100, 1)

    rx = round(float(row["rx_throughput_kbps"]), 1)
    injected = round(float(row["injected_load_kbps"]), 1)

    # Emergency clause: schema-aware, not value-aware for absent fields.
    if "ev_tx_kbps" in row and row["ev_tx_kbps"] is not None and not (
        isinstance(row["ev_tx_kbps"], float) and math.isnan(row["ev_tx_kbps"])
    ):
        ev_val = float(row["ev_tx_kbps"])
        if ev_val > 0:
            ev_delay = float(row["ev_tx_delay_ms"])
            ev_loss_pct = round(float(row["ev_tx_loss"]) * 100, 1)
            incident_clause = (
                f"Active emergency-vehicle transmission detected, "
                f"{_bin_ev_delay(ev_delay)}, {_bin_ev_loss(ev_loss_pct)} on the emergency channel. "
            )
        else:
            incident_clause = "No emergency-vehicle transmission recorded in this sample. "
    else:
        incident_clause = ""

    if dev_count == 0:
        return (
            f"{uav_id} at {altitude} m reports no active connections, no network activity to characterize. "
            f"{incident_clause}"
        ).strip()

    density_label, density_phrase = _bin_device_count(dev_count)
    loss_label = _bin_loss(loss_pct)

    return (
        f"{uav_id} at {altitude} m reports {density_label}, {dev_count} active connections, "
        f"{density_phrase}. "
        f"{incident_clause}"
        f"Link state is {loss_label}, {loss_pct}% loss, {rx} of {injected} kbps delivered."
    )


def convert_csv(input_path, output_path):
    """
    Reads one telemetry CSV and writes a new CSV with one row per input
    row, containing: scene, uav_id, text.

    Works on any of the three known schemas (real2 / Sim3uav / Sim5uav)
    without modification, since telemetry_to_text() detects the loss
    column and the presence of ev_tx_kbps per row.
    """
    import pandas as pd

    df = pd.read_csv(input_path)
    out = pd.DataFrame(
        {
            "scene": df["scene"],
            "uav_id": df["uav_id"],
            "text": df.apply(telemetry_to_text, axis=1),
        }
    )
    out.to_csv(output_path, index=False)
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3:
        # Usage: python telemetry_to_text.py input.csv output.csv
        convert_csv(sys.argv[1], sys.argv[2])
        sys.exit(0)

    import pandas as pd

    f1 = pd.read_csv("combined_real2uav_telemetry.csv")
    f2 = pd.read_csv("combined_Sim3uav_telemetry.csv")
    f3 = pd.read_csv("combined_Sim5uav_telemetry.csv")

    print("--- real2, row 0 (ev active) ---")
    print(telemetry_to_text(f1.iloc[0]))
    print()

    print("--- real2, row with ev == 0 ---")
    ev_zero_row = f1[f1["ev_tx_kbps"] == 0].iloc[0]
    print(telemetry_to_text(ev_zero_row))
    print()

    print("--- real2, device_count == 0 edge case ---")
    print(telemetry_to_text(f1[f1["device_count"] == 0].iloc[0]))
    print()

    print("--- sim3, row 0 (no ev field) ---")
    print(telemetry_to_text(f2.iloc[0]))
    print()

    print("--- sim5, row 0 (total loss) ---")
    print(telemetry_to_text(f3.iloc[0]))
    print()

    print("--- sim5, device_count == 0 edge case ---")
    print(telemetry_to_text(f3[f3["device_count"] == 0].iloc[0]))