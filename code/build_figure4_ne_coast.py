"""
Rebuild Figure 4: real CAL-calibrated tier-crossing lead times for the
NE-coast/East districts, alongside DoM's actual first Amber and Red
warnings for TC Ditwah.

Replaces the previous image (word/media/image6.png in the docx), which
had no backing script anywhere in the project (confirmed by search) and
included Mullaitivu -- one of the 6 confirmed blend60 coverage-gap
districts (Jaffna, Kilinochchi, Mannar, Mullaitivu, Puttalam, Vavuniya;
see district_grid_mapping.py) that show exactly 0.0mm in every hour of
the real blend60 November 2025 record. Mullaitivu is dropped here
without a forced substitute -- Ampara, Batticaloa, Polonnaruwa and
Trincomalee are the only NE-coast-region districts with real, verified
blend60 ground truth (BLEND60_DISTRICTS_VERIFIED).

Uses ditwah_cal_trajectory_v2.py directly -- the project's own
authoritative source for Ditwah's real per-district CAL tier-crossing
lead times (lead-tapered causal smoothing w_max=7 + PAVA cross-threshold
projection), the same script and numbers behind Table 5 and Section 8's
narrative (mean T1=12.7d/T2=14.1d/T3=14.9d, n=19/19/17, reproduced by
this script's own console output before plotting).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

from ditwah_cal_trajectory_v2 import build_ditwah_cal_surface_v2, tier_crossing_dates

DISTRICTS = ["Ampara", "Batticaloa", "Polonnaruwa", "Trincomalee"]
LANDFALL = datetime(2025, 11, 27)
DOM_AMBER_LEAD = 4   # 23 November, T-4d
DOM_RED_LEAD = 2     # 25 November, T-2d, 15:45 SLST

TIERS = ["T1_Hazard", "T2_Impact", "T3_DisasterMgmt"]
TIER_LABELS = {
    "T1_Hazard": "Tier 1 (Hazard, p*=0.50)",
    "T2_Impact": "Tier 2 (Impact, p*=0.30)",
    "T3_DisasterMgmt": "Tier 3 (Disaster mgmt, p*=0.10)",
}
TIER_COLORS = {
    "T1_Hazard": "#1f77b4",
    "T2_Impact": "#2ca02c",
    "T3_DisasterMgmt": "#9467bd",
}


def main():
    print("Building real Ditwah CAL surfaces (ditwah_cal_trajectory_v2)...")
    surfaces = build_ditwah_cal_surface_v2(verbose=True)

    leads = {tier: [] for tier in TIERS}
    for d in DISTRICTS:
        if d not in surfaces:
            raise RuntimeError(f"{d} not covered by real CAL surface -- check district_grid_mapping")
        crossings = tier_crossing_dates(surfaces[d], LANDFALL)
        print(f"{d}: {crossings}")
        for tier in TIERS:
            c = crossings[tier]
            leads[tier].append(c[1] if c is not None else np.nan)

    fig, ax = plt.subplots(figsize=(11.8, 5.6))

    n_districts = len(DISTRICTS)
    n_tiers = len(TIERS)
    bar_width = 0.24
    x = np.arange(n_districts)

    for i, tier in enumerate(TIERS):
        offset = (i - (n_tiers - 1) / 2) * bar_width
        vals = leads[tier]
        ax.bar(x + offset, vals, width=bar_width, label=TIER_LABELS[tier], color=TIER_COLORS[tier])
        for xi, v in zip(x + offset, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.25, f"{int(v)}d", ha="center", va="bottom", fontsize=8)

    ax.axhline(DOM_AMBER_LEAD, color="goldenrod", linestyle="--", linewidth=1.3,
               label="DoM first Amber Warning (23 Nov, T-4d)")
    ax.axhline(DOM_RED_LEAD, color="darkred", linestyle="--", linewidth=1.3,
               label="DoM first Red Warning (25 Nov, T-2d)")

    ax.set_xticks(x)
    ax.set_xticklabels(DISTRICTS)
    ax.set_ylabel("Lead time before landfall (days)")
    ax.set_ylim(0, 17)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    out_path = "figure4_ne_coast_recomputed.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
