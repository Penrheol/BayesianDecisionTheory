"""
Build Figure 3 (Section 5.6): real raw ENS fraction vs CAL-calibrated
P(>=100 mm Amber) at Trincomalee by forecast initialisation date,
12-26 November 2025, for the TC Ditwah landfall target (27 November).

Previously this figure had no backing script anywhere in the project
(confirmed by search) -- this script closes that gap using the same
real, authoritative pipeline used throughout the paper:
  - CAL-calibrated P(>=Amber): ditwah_cal_trajectory_v2.py
    (lead-tapered causal smoothing w_max=7 + PAVA cross-threshold
    projection -- the paper's own authoritative CAL source, Table 5 /
    Section 8).
  - Raw ENS fraction: cal_smoothed_sweep.get_event_data(), unsmoothed
    member_totals >= 100mm (Amber threshold, four_category_calibration.
    CUM_THRESHOLDS).

No in-image title/subtitle: the docx caption already gives the figure
number, district, threshold, and date range.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

from cal_smoothed_sweep import get_event_data
from ditwah_cal_trajectory_v2 import build_ditwah_cal_surface_v2

DISTRICT = "Trincomalee"
AMBER_THRESH = 100.0
LANDFALL = datetime(2025, 11, 27)
DOM_AMBER = datetime(2025, 11, 23)
DOM_RED = datetime(2025, 11, 25)


def build_series():
    event_data = get_event_data()
    ditwah_records = event_data["ditwah"]

    raw_by_init = {}
    for r in ditwah_records:
        if r["district"] == DISTRICT and r["target"] == LANDFALL:
            init = r["target"] - timedelta(days=r["lead"])
            raw_by_init[init] = float((r["member_totals"] >= AMBER_THRESH).mean())

    surfaces = build_ditwah_cal_surface_v2(verbose=False)
    surf = surfaces[DISTRICT]
    cal_by_init = {
        init_date: vals["P_Amber"]
        for (init_date, target), vals in surf.items()
        if target == LANDFALL
    }

    inits = sorted(set(raw_by_init) & set(cal_by_init))
    return inits, [raw_by_init[i] for i in inits], [cal_by_init[i] for i in inits]


def main():
    inits, raw, cal = build_series()

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(inits, raw, "--", color="#4575b4", linewidth=1.8, label="Raw ENS fraction")
    ax.plot(inits, cal, "-", color="#b2182b", linewidth=2.4,
            label="CAL (isotonic, tapered-smoothed + PAVA)")

    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.1)
    ax.text(inits[0], 0.50 + 0.015, "T1 p*=0.5", fontsize=8, color="#c0392b")
    ax.axhline(0.30, color="#e67e22", linestyle="--", linewidth=1.1)
    ax.text(inits[0], 0.30 + 0.015, "T2 p*=0.3", fontsize=8, color="#e67e22")
    ax.axhline(0.10, color="#1f4e9c", linestyle="--", linewidth=1.1)
    ax.text(inits[0], 0.10 + 0.015, "T3 p*=0.1", fontsize=8, color="#1f4e9c")

    ax.axvline(DOM_AMBER, color="goldenrod", linewidth=1.4)
    ax.text(DOM_AMBER, 1.03, "DoM Amber\n23 Nov", fontsize=8, color="goldenrod", ha="center",
            bbox=dict(boxstyle="round", fc="white", ec="goldenrod"))
    ax.axvline(DOM_RED, color="darkred", linewidth=1.4)
    ax.text(DOM_RED, 1.03, "DoM Red\n25 Nov", fontsize=8, color="darkred", ha="center",
            bbox=dict(boxstyle="round", fc="white", ec="darkred"))

    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Forecast initialisation date")
    ax.set_ylabel("P(72 h accumulation ≥ Amber, 100 mm)")
    ax.legend(loc="lower right", fontsize=9)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()

    plt.tight_layout()
    out_path = "figure3_trincomalee_calibration.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

    for i, r, c in zip(inits, raw, cal):
        print(f"{i.date()}  raw={r:.3f}  cal={c:.3f}")


if __name__ == "__main__":
    main()
