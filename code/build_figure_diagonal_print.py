"""
build_figure_diagonal_print.py -- print-ready versions of the diagonal-band
grouped-by-parameter figures (calprob, T1, T2) for embedding in the Ditwah
paper as Figure 1a/1b/1c (v56), replacing the old whole-month rolling-CAL
Figure 1. Same real data/pipeline as build_figure_diagonal_grouped_by_param.py
-- only figure sizing/font/tick density changed for legibility at the
paper's established 6.5in embed width (matching Figure 2/3/4's own
design-canvas-to-embed-width scaling convention, ~0.55-0.6x shrink).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from ditwah_data_ingestion import TARGET_BOUNDARIES, INIT_DATES
from ditwah_cal_trajectory_v2 import build_ditwah_cal_surface_v2
from build_figure_diagonal_multi_district import (
    build_grids_for_district, diagonal_line_xy, landfall_band_x, TIER_ORDER,
)

STRIP_COLORS = {"Green": "#2ca02c", "Yellow": "#f1c40f", "Amber": "#e67e22", "Red": "#c0392b"}
DISTRICTS = ["Ratnapura", "Kegalle", "Kurunegala", "Trincomalee"]


def small_multiples(panel_data, suptitle, out_path, mode, cbar_label=None):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    axes = axes.flatten()

    im_ref = None
    for ax, (district, grid) in zip(axes, panel_data):
        n_init, n_target = grid.shape
        init_index = {d: i for i, d in enumerate(INIT_DATES)}
        target_index = {d: i for i, d in enumerate(TARGET_BOUNDARIES)}

        if mode == "continuous":
            im = ax.imshow(grid, aspect="auto", origin="upper", cmap="YlOrRd", vmin=0, vmax=1,
                            extent=[-0.5, n_target - 0.5, n_init - 0.5, -0.5], zorder=1)
            im_ref = im
        else:
            cmap = ListedColormap([STRIP_COLORS[t] for t in TIER_ORDER])
            norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
            ax.imshow(grid, aspect="auto", origin="upper", cmap=cmap, norm=norm,
                      extent=[-0.5, n_target - 0.5, n_init - 0.5, -0.5], zorder=1)

        band = landfall_band_x(target_index)
        if band:
            ax.axvspan(band[0], band[1], color="lightblue", alpha=0.4, zorder=2)
        xs, ys = diagonal_line_xy(init_index, target_index)
        ax.plot(xs, ys, "--", color="gray", lw=0.8, alpha=0.8, zorder=3)

        x_labels = [d.strftime("%d %b") for d in TARGET_BOUNDARIES]
        y_labels = [d.strftime("%d %b") for d in INIT_DATES]
        x_tick_idx = list(range(0, n_target, 6))
        y_tick_idx = list(range(0, n_init, 6))
        ax.set_xticks(x_tick_idx)
        ax.set_xticklabels([x_labels[i] for i in x_tick_idx], rotation=45, ha="right", fontsize=6.5)
        ax.set_yticks(y_tick_idx)
        ax.set_yticklabels([y_labels[i] for i in y_tick_idx], fontsize=6.5)
        ax.set_title(district, fontsize=9.5, fontweight="bold", color="#c0392b")
        ax.tick_params(length=2, pad=1.5)

    fig.text(0.5, 0.015, "Real target date (72h accumulation boundary)", ha="center", fontsize=8)
    fig.text(0.01, 0.5, "Real forecast issuance (init) date -- first at top",
             va="center", rotation=90, fontsize=8)

    if mode == "continuous":
        cb = fig.colorbar(im_ref, ax=axes.tolist(), pad=0.015, fraction=0.025)
        cb.set_label(cbar_label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    else:
        legend = [Patch(facecolor=STRIP_COLORS[t], label=t) for t in TIER_ORDER]
        fig.legend(handles=legend, loc="upper right", fontsize=7.5, framealpha=0.9,
                   bbox_to_anchor=(0.995, 0.985))

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")


def main():
    cal_surfaces = build_ditwah_cal_surface_v2(verbose=False)

    calprob_panels, t1_panels, t2_panels = [], [], []
    for district in DISTRICTS:
        p_amber_grid, t1_grid, t2_grid, t3_grid, pstar_by_init, init_index, target_index, api_critical = \
            build_grids_for_district(district, cal_surfaces)
        calprob_panels.append((district, p_amber_grid))
        t1_panels.append((district, t1_grid))
        t2_panels.append((district, t2_grid))

    small_multiples(
        calprob_panels, "Figure 1a. Real CAL-calibrated P(rainfall ≥ Amber)",
        "figure1a_calprob_print.png", mode="continuous", cbar_label="P(≥Amber)",
    )
    small_multiples(
        t1_panels, "Figure 1b. T1 Hazard advisory (p*=0.50)",
        "figure1b_t1_print.png", mode="tier",
    )
    small_multiples(
        t2_panels, "Figure 1c. T2 Impact advisory (p*=0.30)",
        "figure1c_t2_print.png", mode="tier",
    )


if __name__ == "__main__":
    main()
