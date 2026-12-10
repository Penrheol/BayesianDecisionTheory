"""
build_figure3_ratnapura_v4.py  (2026-12-03, RSPA-2026-0776 revision)

v4: v3 with the two legend labels for the fixed 0.10 line naming disaster management
(David: Tier 3 is each user's own p*; 0.10 is the disaster-management threshold).
Figure otherwise identical.

Paper Figure 3 (Ratnapura, Tier 3), rebuilt from build_figure5_full.py with
one change to the right panel: the dynamic threshold p*(t) is now drawn for
every initialisation date (V(t) is available daily), instead of only at
12 and 17 November, and the calibration's zero-member floor for P(>=Red)
(0.0789) is marked, because the dynamic threshold falls below it once
V(t) exceeds about 0.2 (Section 5.5). Same data as before: V(t) from
compute_vt_table4.build_api_series (ERA5-Land, gamma_API = 0.85,
API_critical on 17 Nov); CAL and raw ENS P(>=150 mm/72 h) for the landfall
target from fig_data.json (identical to the ditwah_cal_trajectory_v2
surface: 0.383 at lead 15). Threshold formula is Eq. 3.11:
p*(t) = max(0.10 / [1 + 1.5 V(t) 0.9], 0.05).

Writes figure3_ratnapura_v4.png (and the two panel PNGs) in the BDT root.
Does not overwrite the earlier figure5_* files.
"""
import json
from datetime import date, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from compute_vt_table4 import build_api_series  # noqa: E402

BETA, P_BASE, FLOOR = 1.5, 0.10, 0.05
CAL_FLOOR = 0.0789
REF_DATE = date(2025, 11, 17)
LANDFALL = date(2025, 11, 27)
DOM_AMBER = date(2025, 11, 23)


def p_star(v):
    return max(P_BASE / (1 + BETA * v * (1 - P_BASE)), FLOOR)


def left_panel(API, api_critical):
    days = [d for d in sorted(API["Ratnapura"]) if date(2025, 11, 1) <= d <= date(2025, 11, 30)]
    v = [API["Ratnapura"][d] / api_critical for d in days]
    p = [p_star(x) for x in v]
    fig, ax1 = plt.subplots(figsize=(9, 7.5))
    ax1.fill_between(days, v, color="#bcd4ea", alpha=0.6)
    ax1.plot(days, v, color="#1f4e9c", lw=2.4, label="V(t)")
    ax1.axhline(1.0, color="grey", linestyle="--", linewidth=1.3, label="V(t) = 1.0")
    ax1.set_ylim(0, max(v) * 1.12)
    ax1.set_ylabel("Vulnerability V(t)")
    ax1.set_xlabel("Date (November 2025)")
    ax2 = ax1.twinx()
    ax2.plot(days, p, color="#8b0000", lw=2.2, linestyle="-.", label="p*(t) dynamic (Eq. 3.11)")
    ax2.axhline(P_BASE, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.7, label="Fixed disaster-management p* = 0.10")
    ax2.set_ylim(0, 0.12)
    ax2.set_ylabel("Dynamic threshold p*(t)", color="#8b0000")
    ax1.axvline(REF_DATE, color="grey", linestyle=":", linewidth=1.1)
    ax1.text(REF_DATE, max(v) * 0.33, " 17 Nov\n calibration", fontsize=8, color="grey", style="italic")
    ax1.axvline(DOM_AMBER, color="#b8860b", linewidth=1.6)
    ax1.text(DOM_AMBER, max(v) * 0.78, "DoM\nAmber\n23 Nov", fontsize=8, color="#b8860b", ha="center",
             bbox=dict(boxstyle="round", fc="white", ec="#b8860b"))
    ax1.axvline(LANDFALL, color="#8b0000", linewidth=1.6)
    ax1.text(LANDFALL, max(v) * 0.92, "TC Ditwah\nlandfall\n27 Nov", fontsize=8, color="#8b0000", ha="center",
             bbox=dict(boxstyle="round", fc="white", ec="#8b0000"))
    l1, b1 = ax1.get_legend_handles_labels()
    l2, b2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, b1 + b2, loc="upper left", fontsize=8.5)
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    fig.tight_layout()
    fig.savefig("figure3_left_v4.png", dpi=150)
    plt.close(fig)


def right_panel(API, api_critical):
    rows = json.load(open("fig_data.json"))["Ratnapura"]
    leads = [r["lead"] for r in rows]
    cal = [r["cal_red"] for r in rows]
    raw = [r["raw_red"] for r in rows]
    dyn = [p_star(API["Ratnapura"][LANDFALL - timedelta(days=L)] / api_critical) for L in leads]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.plot(leads, raw, "--", color="#999999", lw=1.8, label="Raw ENS fraction")
    ax.plot(leads, cal, "-", color="#d97b16", lw=2.4, label="CAL P(≥150 mm / 72 h)")
    ax.axhline(P_BASE, ls="--", color="#1f4e9c", lw=1.6, label="Fixed disaster-management p* = 0.10 (Tier 3)")
    ax.plot(leads, dyn, "-.", color="#8b0000", lw=2.0, label="Dynamic p*(t), Eq. 3.11")
    ax.axhline(CAL_FLOOR, ls=":", color="#555555", lw=1.2, label="CAL value with no member ≥150 mm (0.079)")
    ax.invert_xaxis()
    ax.set_xlabel("Lead time — days before TC Ditwah landfall (27 Nov)")
    ax.set_ylabel("P(72 h ≥ 150 mm)  /  decision threshold p*")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig("figure3_right_v4.png", dpi=150)
    plt.close(fig)
    for L, c, r, p in zip(leads, cal, raw, dyn):
        print(f"lead {L:2d} ({LANDFALL - timedelta(days=L):%d %b}): CAL {c:.3f} raw {r:.3f} p*dyn {p:.3f}")


def main():
    _, API = build_api_series(["Ratnapura"])
    api_critical = API["Ratnapura"][REF_DATE]
    left_panel(API, api_critical)
    right_panel(API, api_critical)
    left, right = Image.open("figure3_left_v4.png"), Image.open("figure3_right_v4.png")
    h = max(left.height, right.height)
    left = left.resize((int(left.width * h / left.height), h))
    right = right.resize((int(right.width * h / right.height), h))
    out = Image.new("RGB", (left.width + right.width, h), "white")
    out.paste(left, (0, 0))
    out.paste(right, (left.width, 0))
    out.save("figure3_ratnapura_v4.png")
    print("Saved figure3_ratnapura_v4.png", out.size)


if __name__ == "__main__":
    main()
