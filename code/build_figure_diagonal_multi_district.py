"""
build_figure_diagonal_multi_district.py -- David, 2026-07-21: "let's look
at a few other places." Reruns the now-settled diagonal-band format
(calibrated P(>=Amber), T1 tier, T2 tier, T3 tier -- all real, discrete
G/Y/A/R where applicable) for two more real districts:
  - Kegalle: the paper's other primary profiled landslide district
    (paired with Ratnapura throughout this project), also Wet-zone.
  - Kurunegala: the driest of the 19 verified districts (used earlier
    this session for the "much drier place" comparison), NOT one of the
    paper's 5 real landslide-profiled districts -- included deliberately
    as a contrast case for T3, which is landslide-specific and only
    validated for the profiled 5 (real caveat, printed below).

Same real data pipeline throughout, no new assumptions.
"""
from datetime import timedelta

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from ditwah_data_ingestion import TARGET_BOUNDARIES, INIT_DATES
from ditwah_cal_trajectory_v2 import build_ditwah_cal_surface_v2, LANDFALL_TARGETS
from ditwah_dynamic_t3 import get_v_series, dynamic_t3_pstar, PROFILED_DISTRICTS

STRIP_COLORS = {"Green": "#2ca02c", "Yellow": "#f1c40f", "Amber": "#e67e22", "Red": "#c0392b"}
TIER_ORDER = ["Green", "Yellow", "Amber", "Red"]
TIER_TO_INT = {t: i for i, t in enumerate(TIER_ORDER)}

DISTRICTS = ["Kegalle", "Kurunegala"]


def tier_color(p_star, py, pa, pr):
    if pr >= p_star:
        return "Red"
    if pa >= p_star:
        return "Amber"
    if py >= p_star:
        return "Yellow"
    return "Green"


def diagonal_line_xy(init_index, target_index):
    xs, ys = [], []
    for date, ti in sorted(target_index.items()):
        if date in init_index:
            xs.append(ti)
            ys.append(init_index[date])
    return xs, ys


def landfall_band_x(target_index):
    idx = [target_index[d] for d in LANDFALL_TARGETS if d in target_index]
    if not idx:
        return None
    return min(idx) - 0.5, max(idx) + 0.5


def setup_axes(ax, n_init, n_target, target_index, init_index, title):
    band = landfall_band_x(target_index)
    if band:
        ax.axvspan(band[0], band[1], color="lightblue", alpha=0.35, zorder=2)
    xs, ys = diagonal_line_xy(init_index, target_index)
    ax.plot(xs, ys, "--", color="gray", lw=1.2, alpha=0.8, zorder=3)
    x_labels = [d.strftime("%d %b") for d in TARGET_BOUNDARIES]
    y_labels = [d.strftime("%d %b") for d in INIT_DATES]
    x_tick_idx = list(range(0, n_target, 3))
    y_tick_idx = list(range(0, n_init, 3))
    ax.set_xticks(x_tick_idx)
    ax.set_xticklabels([x_labels[i] for i in x_tick_idx], rotation=45, ha="right")
    ax.set_yticks(y_tick_idx)
    ax.set_yticklabels([y_labels[i] for i in y_tick_idx])
    ax.set_xlabel("Real target date (72h accumulation boundary)")
    ax.set_ylabel("Real forecast issuance (init) date -- first forecast at top")
    ax.set_title(title, fontsize=11)


def make_continuous(grid, title, cbar_label, out_path, target_index, init_index):
    n_init, n_target = grid.shape
    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(grid, aspect="auto", origin="upper", cmap="YlOrRd", vmin=0, vmax=1,
                   extent=[-0.5, n_target - 0.5, n_init - 0.5, -0.5], zorder=1)
    setup_axes(ax, n_init, n_target, target_index, init_index, title)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
    cb.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


def make_tier(grid, title, out_path, target_index, init_index):
    n_init, n_target = grid.shape
    fig, ax = plt.subplots(figsize=(12, 9))
    cmap = ListedColormap([STRIP_COLORS[t] for t in TIER_ORDER])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    ax.imshow(grid, aspect="auto", origin="upper", cmap=cmap, norm=norm,
              extent=[-0.5, n_target - 0.5, n_init - 0.5, -0.5], zorder=1)
    setup_axes(ax, n_init, n_target, target_index, init_index, title)
    legend = [Patch(facecolor=STRIP_COLORS[t], label=t) for t in TIER_ORDER]
    ax.legend(handles=legend, loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


def build_grids_for_district(district, cal_surfaces):
    cal_surface = cal_surfaces[district]
    v_series, api_critical = get_v_series(district)

    n_init, n_target = len(INIT_DATES), len(TARGET_BOUNDARIES)
    p_amber_grid = np.full((n_init, n_target), np.nan)
    t1_grid = np.full((n_init, n_target), np.nan)
    t2_grid = np.full((n_init, n_target), np.nan)
    t3_grid = np.full((n_init, n_target), np.nan)
    pstar_by_init = {}

    init_index = {d: i for i, d in enumerate(INIT_DATES)}
    target_index = {d: i for i, d in enumerate(TARGET_BOUNDARIES)}

    for ti, target in enumerate(TARGET_BOUNDARIES):
        for lead in range(1, 16):
            init_date = target - timedelta(days=lead)
            if init_date not in init_index:
                continue
            ii = init_index[init_date]
            cal_entry = cal_surface.get((init_date, target))
            if cal_entry is None:
                continue
            py, pa, pr = cal_entry["P_Yellow"], cal_entry["P_Amber"], cal_entry["P_Red"]
            p_amber_grid[ii, ti] = pa
            t1_grid[ii, ti] = TIER_TO_INT[tier_color(0.50, py, pa, pr)]
            t2_grid[ii, ti] = TIER_TO_INT[tier_color(0.30, py, pa, pr)]
            v_t = v_series.get(init_date.date())
            if v_t is not None:
                p_star_dyn = dynamic_t3_pstar(v_t)
                pstar_by_init[init_date] = p_star_dyn
                t3_grid[ii, ti] = TIER_TO_INT[tier_color(p_star_dyn, py, pa, pr)]

    return p_amber_grid, t1_grid, t2_grid, t3_grid, pstar_by_init, init_index, target_index, api_critical


def main():
    cal_surfaces = build_ditwah_cal_surface_v2(verbose=False)

    for district in DISTRICTS:
        print(f"\n{'='*80}\n{district}\n{'='*80}")
        if district not in PROFILED_DISTRICTS:
            print(f"NOTE: {district} is NOT one of the paper's 5 real landslide-profiled districts "
                  f"-- T3 result shown for comparison, not institutionally validated for this district.")

        p_amber_grid, t1_grid, t2_grid, t3_grid, pstar_by_init, init_index, target_index, api_critical = \
            build_grids_for_district(district, cal_surfaces)

        n_valid = int(np.sum(~np.isnan(p_amber_grid)))
        print(f"Real API_critical={api_critical:.1f}, {n_valid} valid grid cells")
        for label, grid in [("T1", t1_grid), ("T2", t2_grid), ("T3", t3_grid)]:
            n_valid_g = int(np.sum(~np.isnan(grid)))
            counts = {t: int(np.sum(grid == TIER_TO_INT[t])) for t in TIER_ORDER}
            pct = "  ".join(f"{t}={100*counts[t]/n_valid_g:.1f}%" for t in TIER_ORDER)
            print(f"  {label}: {pct}")

        dlow = district.lower().replace(" ", "")
        make_continuous(
            p_amber_grid, f"{district}: real CAL-calibrated P(rainfall ≥ Amber)",
            "P(≥Amber), calibrated", f"figure_diagonal_calprob_{dlow}.png", target_index, init_index,
        )
        make_tier(t1_grid, f"{district}: T1 Hazard advisory (p*=0.50)",
                  f"figure_diagonal_t1_tier_{dlow}.png", target_index, init_index)
        make_tier(t2_grid, f"{district}: T2 Impact advisory (p*=0.30)",
                  f"figure_diagonal_t2_tier_{dlow}.png", target_index, init_index)
        make_tier(t3_grid, f"{district}: T3 NBRI Landslide Risk advisory (dynamic p*(t))"
                            f"{'  [not a profiled district]' if district not in PROFILED_DISTRICTS else ''}",
                  f"figure_diagonal_t3_tier_{dlow}.png", target_index, init_index)


if __name__ == "__main__":
    main()
