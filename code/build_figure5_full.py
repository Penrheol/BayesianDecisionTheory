"""
Rebuild Figure 5 (both panels) for Ratnapura with the corrected dynamic
Tier 3 floor (0.05, Section 4.4), replacing the previously-reused left
panel whose p*(t) curve was clipped at the old, incorrect floor (0.02).
V(t) itself is unchanged (calibration-method-independent, Section 9.6);
only the p*(t) floor-clip changes. Real ERA5-Land Oct+Nov 2025 data,
same pipeline as compute_vt_table4.py/build_figure2_vt.py.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import date, datetime
from PIL import Image

from compute_vt_table4 import build_api_series

BETA, P_BASE, FLOOR = 1.5, 0.10, 0.05
REF_DATE = date(2025, 11, 17)
LANDFALL = date(2025, 11, 27)
DOM_AMBER = date(2025, 11, 23)


def p_star(v):
    return max(P_BASE / (1 + BETA * v * (1 - P_BASE)), FLOOR)


def build_left_panel():
    all_days, API = build_api_series(["Ratnapura"])
    api_critical = API["Ratnapura"][REF_DATE]
    plot_days = [d for d in all_days if date(2025, 11, 1) <= d <= date(2025, 11, 30)]
    v_series = [API["Ratnapura"][d] / api_critical for d in plot_days]
    p_series = [p_star(v) for v in v_series]

    fig, ax1 = plt.subplots(figsize=(9, 7.5))
    ax1.fill_between(plot_days, v_series, color="#bcd4ea", alpha=0.6)
    ax1.plot(plot_days, v_series, color="#1f4e9c", lw=2.4, label="V(t)")
    ax1.axhline(1.0, color="grey", linestyle="--", linewidth=1.3, label="V(t) = 1.0")
    ax1.set_ylim(0, max(v_series) * 1.12)
    ax1.set_ylabel("Vulnerability V(t)")
    ax1.set_xlabel("Date (November 2025)")

    ax2 = ax1.twinx()
    ax2.plot(plot_days, p_series, color="#8b0000", lw=2.2, linestyle="-.", label="p*(t) dynamic")
    ax2.axhline(P_BASE, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.7, label="Fixed p* = 0.1")
    ax2.set_ylim(0, 0.12)
    ax2.set_ylabel("Dynamic threshold p*(t)", color="#8b0000")

    ax1.axvline(REF_DATE, color="grey", linestyle=":", linewidth=1.1)
    ax1.text(REF_DATE, max(v_series) * 0.33, " 17 Nov\n calibration", fontsize=8, color="grey", style="italic")
    ax1.axvline(DOM_AMBER, color="#b8860b", linewidth=1.6)
    ax1.text(DOM_AMBER, max(v_series) * 0.78, "DoM\nAmber\n23 Nov", fontsize=8, color="#b8860b", ha="center",
              bbox=dict(boxstyle="round", fc="white", ec="#b8860b"))
    ax1.axvline(LANDFALL, color="#8b0000", linewidth=1.6)
    ax1.text(LANDFALL, max(v_series) * 0.92, "TC Ditwah\nlandfall\n27 Nov", fontsize=8, color="#8b0000", ha="center",
              bbox=dict(boxstyle="round", fc="white", ec="#8b0000"))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    fig.tight_layout()
    fig.savefig("figure5_left_v2.png", dpi=150)
    plt.close(fig)
    print("Saved figure5_left_v2.png")
    return v_series, plot_days, api_critical


def build_right_panel():
    with open("fig_data.json") as f:
        FIG_DATA = json.load(f)
    rows = FIG_DATA["Ratnapura"]
    leads = [r["lead"] for r in rows]
    cal_red = [r["cal_red"] for r in rows]
    raw_red = [r["raw_red"] for r in rows]

    # Real V(t) values at the two available real dates (12 Nov lead=15, 17 Nov lead=10)
    # from the Ratnapura API series, using the CORRECTED floor.
    all_days, API = build_api_series(["Ratnapura"])
    api_critical = API["Ratnapura"][REF_DATE]
    v_12nov = API["Ratnapura"][date(2025, 11, 12)] / api_critical
    v_17nov = API["Ratnapura"][REF_DATE] / api_critical
    pstar_12nov = p_star(v_12nov)
    pstar_17nov = p_star(v_17nov)

    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.plot(leads, raw_red, "--", color="#999999", lw=1.8, label="Raw ENS fraction")
    ax.plot(leads, cal_red, "-", color="#d97b16", lw=2.4, label="CAL P(≥150 mm / 72 h)")
    ax.axhline(0.10, ls="--", color="#1f4e9c", lw=1.6, label="Fixed T3 p* = 0.1")

    known_lead = [15, 10]
    known_pstar = [pstar_12nov, pstar_17nov]
    ax.plot(known_lead, known_pstar, "D", color="#8b0000", ms=8, zorder=5,
            label="Dynamic p*(t): only 2 dates available\n(Table 4 / Sec. 8.6, V(t)-derived)")
    ax.annotate(f"V(t)={v_12nov:.3f}\np*(t)={pstar_12nov:.3f}", (15, known_pstar[0]), textcoords="offset points",
                xytext=(-58, -32), fontsize=8, color="#8b0000")
    ax.annotate(f"V(t)={v_17nov:.3f}\np*(t)={pstar_17nov:.3f}", (10, known_pstar[1]), textcoords="offset points",
                xytext=(10, -32), fontsize=8, color="#8b0000")

    ax.invert_xaxis()
    ax.set_xlabel("Lead time — days before TC Ditwah landfall (27 Nov)")
    ax.set_ylabel("P(72 h ≥ 150 mm)  /  decision threshold p*")
    ax.set_ylim(-0.08, 1.05)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.82), fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig("figure5_right_v2.png", dpi=150)
    plt.close(fig)
    print(f"Saved figure5_right_v2.png  (V(t)@12Nov={v_12nov:.3f} p*={pstar_12nov:.3f}, "
          f"V(t)@17Nov={v_17nov:.3f} p*={pstar_17nov:.3f})")


def combine():
    left = Image.open("figure5_left_v2.png")
    right = Image.open("figure5_right_v2.png")
    h = max(left.height, right.height)
    left = left.resize((int(left.width * h / left.height), h))
    right = right.resize((int(right.width * h / right.height), h))
    combined = Image.new("RGB", (left.width + right.width, h), "white")
    combined.paste(left, (0, 0))
    combined.paste(right, (left.width, 0))
    combined.save("figure5_combined_v2.png")
    print("Saved figure5_combined_v2.png", combined.size)


if __name__ == "__main__":
    build_left_panel()
    build_right_panel()
    combine()
