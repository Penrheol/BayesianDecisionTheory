"""
build_figure2_vt_v2.py  (2026-12-10, RSPA-2026-0776 revision)

v2: build_figure2_vt.py with two legend labels corrected: the fixed 0.10 line
names disaster management (as Figure 3 v4), and the floor cites Section 3.4
(the timely-action floor; Section 4.4 is the predictability metric). Same data,
same size (11 x 9 in at 150 dpi). Usage: python build_figure2_vt_v2.py [OUT.png]

Original docstring:

Rebuild Figure 2: Vulnerability Index V(t) and dynamic Tier 3 slope-failure
threshold p*(t), for the paper's own established "critical district" set
(Section 8.6: "the five most severely affected central and southern
districts -- Ratnapura, Kegalle, Kandy, Kalutara, Matale"), using REAL
ERA5-Land 0.1 deg October+November 2025 data and the real formula from
Section 4.5 (API_critical = API value on 17 November 2025).

Replaces the previous image2.png, which showed the WRONG district set (NE
coast: Trincomalee/Batticaloa/Mullaitivu/Ampara/Polonnaruwa -- apparently
copy-pasted from Figure 4's district list) under a caption claiming "all 25
Sri Lanka districts" -- neither the districts nor, most likely, the
underlying data were real for that image. No source script for it existed
in this project (confirmed by search), consistent with the memory note
that the original V(t)/API pipeline was lost.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import date

from compute_vt_table4 import build_api_series

CRITICAL_DISTRICTS = ["Ratnapura", "Kegalle", "Kandy", "Kalutara", "Matale"]
COLORS = {
    "Ratnapura": "#1f77b4", "Kegalle": "#d62728", "Kandy": "#2ca02c",
    "Kalutara": "#9467bd", "Matale": "#ff7f0e",
}

REF_DATE = date(2025, 11, 17)
LANDFALL = date(2025, 11, 27)
DOM_AMBER = date(2025, 11, 23)
DOM_RED = date(2025, 11, 25)

BETA = 1.5
P_BASE = 0.10
FLOOR = 0.05  # corrected: p_timely ~= 0.05 exceeds 1/N_ens ~= 0.02 and is binding (Section 3.4)


def p_star(v):
    return max(P_BASE / (1 + BETA * v * (1 - P_BASE)), FLOOR)


def main():
    all_days, API = build_api_series(CRITICAL_DISTRICTS)

    # Plot window: 1 November - 1 December (matches the paper's existing
    # figure convention for this chart)
    plot_days = [d for d in all_days if date(2025, 11, 1) <= d <= date(2025, 12, 1)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    for d in CRITICAL_DISTRICTS:
        api_critical = API[d][REF_DATE]
        v_series = [API[d][day] / api_critical for day in plot_days]
        ax1.plot(plot_days, v_series, label=d, color=COLORS[d], linewidth=1.8)
        p_series = [p_star(v) for v in v_series]
        ax2.plot(plot_days, p_series, color=COLORS[d], linewidth=1.8)

    ax1.axhline(1.0, color="grey", linestyle="--", linewidth=1.2, label="V(t) = 1  (API = API$_{critical}$)")
    ax1.axvline(REF_DATE, color="grey", linestyle=":", linewidth=1.0)
    ax1.text(REF_DATE, ax1.get_ylim()[1]*0.05, " API$_{critical}$\n calibration\n 17 Nov",
              fontsize=8, color="grey", style="italic")

    for ax in (ax1, ax2):
        ax.axvline(DOM_AMBER, color="goldenrod", linewidth=1.3)
        ax.axvline(DOM_RED, color="darkred", linewidth=1.3)
        ax.axvline(LANDFALL, color="firebrick", linewidth=1.5)
        ax.grid(alpha=0.3)

    ax1.text(DOM_AMBER, ax1.get_ylim()[1]*0.9, "DoM\nAmber\n23 Nov", fontsize=7.5, color="goldenrod", ha="center")
    ax1.text(DOM_RED, ax1.get_ylim()[1]*0.78, "DoM\nRed\n25 Nov", fontsize=7.5, color="darkred", ha="center")
    ax1.text(LANDFALL, ax1.get_ylim()[1]*0.66, "TC Ditwah\nlandfall\n27 Nov", fontsize=7.5, color="firebrick", ha="center")

    ax1.set_ylabel("Vulnerability Index\nV(t) = API(t) / API$_{critical}$")
    ax1.legend(loc="upper left", fontsize=9, ncol=2)

    ax2.axhline(P_BASE, color="steelblue", linestyle="--", linewidth=1.2, label="Fixed disaster-management p* = 0.10")
    ax2.axhline(FLOOR, color="grey", linestyle=":", linewidth=1.2, label="Floor p* = 0.050 (Section 3.4: p_timely)")
    ax2.set_ylabel("Dynamic slope-failure\nthreshold p*(t)")
    ax2.set_xlabel("Date (November 2025)")
    ax2.legend(loc="upper right", fontsize=9)

    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    fig.autofmt_xdate()

    plt.tight_layout()
    out_path = sys.argv[1] if len(sys.argv) > 1 else "figure2_vt_critical_districts_v2.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
