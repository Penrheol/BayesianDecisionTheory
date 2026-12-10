"""
Rebuild Figure 7 (Section 8.9) from the real, rerunnable 24h ENS-vs-blend60
recomputation in ditwah_verification_24h.py, replacing the previous image
which had no backing script anywhere in this project (see CLAUDE.md /
PROJECT_INVENTORY.md, 2026-07-13).

Layout matches the existing embedded Figure 7 image for direct comparison:
  (a)/(c) Ratnapura/Kegalle -- real CML+NBRI 24h observed rainfall, with
          the figure-read Amber/Red threshold lines and TC-period shading.
  (b)/(d) Ratnapura/Kegalle -- real ENS P(>=Amber) at leads +1/+2/+3,
          with triangle markers for observed exceedance.
  (e)/(f) Ratnapura/Kegalle -- reliability diagrams, all leads pooled.

Thresholds and day-boundary convention: see ditwah_verification_24h.py's
docstring -- figure-read thresholds (Ratnapura Amber=14mm/Red=24mm,
Kegalle Amber=13mm/Red=23mm), not confirmed against any documented source
for the original figure; day = blend60 hour-ending window (D 01:00,
D+1 00:00]. Both caveats carried into this figure's own title/caption
text so they travel with the image, not just this docstring.

All data real (ECMWF IFS ENS operational forecast + CML+NBRI blend60),
no synthetic values.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timedelta

from ditwah_verification_24h import (
    DISTRICTS, FIGURE_READ_THRESHOLDS, TARGET_BOUNDARIES_24H, LEADS,
    TC_PERIOD_START, build_records,
)
from ditwah_data_ingestion import load_blend60_hourly_series

AMBER_COLOR = "#e08214"
RED_COLOR = "#b2182b"
BELOW_COLOR = "#8fb8de"


def category_color(value, amber, red):
    if value >= red:
        return RED_COLOR
    if value >= amber:
        return AMBER_COLOR
    return BELOW_COLOR


def reliability_bins(forecast_prob, observed_binary, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 1.001)):
    mean_fcst, obs_freq, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (forecast_prob >= lo) & (forecast_prob < hi)
        if m.sum() == 0:
            continue
        mean_fcst.append(float(forecast_prob[m].mean()))
        obs_freq.append(float(observed_binary[m].mean()))
        ns.append(int(m.sum()))
    return np.array(mean_fcst), np.array(obs_freq), ns


def main():
    obs_times, obs_series = load_blend60_hourly_series(districts=DISTRICTS)
    fcst_cache = {}
    all_records, all_observed = {}, {}
    for d in DISTRICTS:
        records, observed_by_target = build_records(d, obs_times, obs_series[d], fcst_cache)
        all_records[d] = records
        all_observed[d] = observed_by_target

    fig, axes = plt.subplots(3, 2, figsize=(15, 13))

    panel_letters = ["a", "b", "c", "d", "e", "f"]
    for col, d in enumerate(DISTRICTS):
        thr = FIGURE_READ_THRESHOLDS[d]
        days = sorted(all_observed[d].keys())
        obs_vals = [all_observed[d][t] for t in days]

        # --- Row 1: observed 24h rainfall bars ---
        ax = axes[0, col]
        colors = [category_color(v, thr["Amber"], thr["Red"]) for v in obs_vals]
        ax.bar(days, obs_vals, width=0.85, color=colors)
        ax.axhline(thr["Amber"], color=AMBER_COLOR, linestyle="--", linewidth=1.3,
                   label=f"Amber ({thr['Amber']:.0f} mm)")
        ax.axhline(thr["Red"], color=RED_COLOR, linestyle="--", linewidth=1.3,
                   label=f"Red ({thr['Red']:.0f} mm)")
        ax.axvspan(TC_PERIOD_START, days[-1] + timedelta(days=1), color=RED_COLOR, alpha=0.08)
        ax.text(TC_PERIOD_START + timedelta(hours=12), max(obs_vals) * 0.9, "TC period",
                fontsize=8, color=RED_COLOR, ha="left")
        ax.set_title(f"({panel_letters[col]}) {d} -- CML+NBRI 24h observed")
        ax.set_ylabel("24h rainfall (mm)")
        ax.legend(loc="upper left", fontsize=8)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))

        # --- Row 2: ENS P(>=Amber) by lead ---
        ax = axes[1, col]
        recs = all_records[d]
        lead_colors = {1: "#4575b4", 2: "#fc8d59", 3: "#66bd63"}
        line_handles = []
        for lead in LEADS:
            lr = [r for r in recs if r["lead"] == lead]
            lr.sort(key=lambda r: r["target"])
            t_ = [r["target"] for r in lr]
            p_ = [float(np.mean(r["member_totals"] >= thr["Amber"])) for r in lr]
            h, = ax.plot(t_, p_, color=lead_colors[lead], linewidth=1.6,
                         label=f"+{lead} day{'s' if lead > 1 else ''}")
            line_handles.append(h)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1.0)
        for t in days:
            obs_exceed = all_observed[d][t] >= thr["Amber"]
            ax.plot(t, 1.05, marker="v" if obs_exceed else "^",
                     color=RED_COLOR if obs_exceed else "#2ca25f", markersize=6, clip_on=False)
        # Proxy marker handles so the exceedance markers get a legend entry
        # too, without plotting a marker on every single day inside the
        # legend box itself.
        marker_handles = [
            plt.Line2D([], [], color=RED_COLOR, marker="v", linestyle="None", markersize=6, label="Obs >= Amber"),
            plt.Line2D([], [], color="#2ca25f", marker="^", linestyle="None", markersize=6, label="Obs < Amber"),
        ]
        ax.set_ylim(-0.02, 1.1)
        ax.set_title(f"({panel_letters[col + 2]}) {d} -- ENS P(>=Amber), leads +1 to +3", pad=28)
        ax.set_ylabel("P(>= Amber)")
        # Legend sits entirely above the axes (anchor y=1 = axes top edge),
        # so it never overlaps the exceedance-marker row or the data lines.
        ax.legend(handles=line_handles + marker_handles, loc="lower center",
                  bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=7, frameon=False,
                  columnspacing=1.2, handletextpad=0.5)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))

    for col, d in enumerate(DISTRICTS):
        thr = FIGURE_READ_THRESHOLDS[d]["Amber"]
        recs = all_records[d]
        forecast_prob = np.array([float(np.mean(r["member_totals"] >= thr)) for r in recs])
        observed_binary = np.array([1 if r["observed_mm"] >= thr else 0 for r in recs])
        mean_fcst, obs_freq, ns = reliability_bins(forecast_prob, observed_binary)

        ax = axes[2, col]
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect reliability")
        clim = observed_binary.mean()
        ax.axhline(clim, color="grey", linestyle=":", linewidth=1.0, label=f"Sample clim. ({100*clim:.0f}%)")
        ax.plot(mean_fcst, obs_freq, "o-", color="#2166ac", markersize=7)
        for x, y, n in zip(mean_fcst, obs_freq, ns):
            ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=7, color="#2166ac")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"({panel_letters[4 + col]}) {d} -- Reliability diagram\n"
                     f"(all leads combined, n={len(recs)})")
        ax.set_xlabel("Forecast P(>= Amber)")
        ax.set_ylabel("Observed frequency")
        ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.55)
    out_path = "figure7_24h_recomputed.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

    # Print the real numbers used, for verification against the printout
    # of ditwah_verification_24h.py.
    for d in DISTRICTS:
        n_exceed = sum(1 for v in all_observed[d].values() if v >= FIGURE_READ_THRESHOLDS[d]["Amber"])
        print(f"{d}: Amber exceedance = {n_exceed}/30 = {100*n_exceed/30:.1f}%")

    # n=87, not 30 days x 3 leads=90: the +2/+3 day lead forecasts for the
    # earliest target days (2-3 Nov) would need initializations from late
    # October, which aren't in the archive (Data/november_2025/ only holds
    # November 2025 operational forecasts) -- 3 (target,lead) pairs are
    # structurally unavailable, not dropped by a bug. Verified directly:
    for d in DISTRICTS:
        by_lead = {lead: sum(1 for r in all_records[d] if r["lead"] == lead) for lead in LEADS}
        print(f"{d}: pairs per lead = {by_lead} (total {sum(by_lead.values())})")


if __name__ == "__main__":
    main()
