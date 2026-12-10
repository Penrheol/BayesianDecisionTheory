"""
Final CAL-based probability trajectory for TC Ditwah (v2): built on the
lead-dependent tapered-causal-smoothed raw fraction (w_max=7, tapering
to no smoothing at lead=1), validated in cal_smoothed_sweep.py as the
best-performing, leakage-free variant (real out-of-sample Brier/AUC
improvement over both unsmoothed CAL and flat-window smoothed CAL).

Supersedes ditwah_cal_trajectory.py (v1, unsmoothed) for all Section 9
recomputation purposes.
"""
import numpy as np
from datetime import datetime, timedelta

from four_category_calibration import CUM_THRESHOLDS, HISTORICAL_EVENTS
from four_event_cal_vs_ens import isotonic_cal_fit_predict
from cal_smoothed_sweep import get_event_data
from cal_smoothed import add_tapered_smoothed_fraction
from sklearn.isotonic import isotonic_regression

W_MAX = 7
LEAD_MAX = 15

LANDFALL_TARGETS = [datetime(2025, 11, 27), datetime(2025, 11, 28)]

TIER_DEFS = {
    "T1_Hazard": {"category": "Amber", "p_star": 0.50},
    "T2_Impact": {"category": "Amber", "p_star": 0.30},
    "T3_DisasterMgmt": {"category": "Red", "p_star": 0.10},
}


def build_ditwah_cal_surface_v2(verbose=True):
    event_data = get_event_data()
    all_events = ["ditwah"] + HISTORICAL_EVENTS

    for e in all_events:
        for name, thresh in CUM_THRESHOLDS.items():
            add_tapered_smoothed_fraction(event_data[e], name, thresh, w_max=W_MAX, lead_max=LEAD_MAX)

    ditwah_records = event_data["ditwah"]
    train_records = [r for e in HISTORICAL_EVENTS for r in event_data[e]]

    cal_fitted = {}
    for name, thresh in CUM_THRESHOLDS.items():
        train_prob = np.array([r["smoothed_frac"][name] for r in train_records])
        train_obs = np.array([1 if r["observed_mm"] >= thresh else 0 for r in train_records])
        test_prob = np.array([r["smoothed_frac"][name] for r in ditwah_records])
        cal_fitted[name] = isotonic_cal_fit_predict(train_prob, train_obs, test_prob)

    triples = np.stack([cal_fitted["Yellow"], cal_fitted["Amber"], cal_fitted["Red"]], axis=1)
    projected = np.array([isotonic_regression(row, increasing=False) for row in triples])

    surfaces = {}
    for i, r in enumerate(ditwah_records):
        d = r["district"]
        if d not in surfaces:
            surfaces[d] = {}
        target = r["target"]
        lead = r["lead"]
        init_date = target - timedelta(days=lead)
        surfaces[d][(init_date, target)] = {
            "P_Yellow": float(projected[i, 0]),
            "P_Amber": float(projected[i, 1]),
            "P_Red": float(projected[i, 2]),
            "lead": lead,
        }
    return surfaces


def tier_crossing_dates(surface, landfall_target):
    entries = sorted(
        [(init, vals) for (init, target), vals in surface.items() if target == landfall_target],
        key=lambda x: x[0],
    )
    if not entries:
        return {name: None for name in TIER_DEFS}
    results = {}
    for tier_name, spec in TIER_DEFS.items():
        key = "P_Amber" if spec["category"] == "Amber" else "P_Red"
        p_star = spec["p_star"]
        crossing = None
        for idx in range(len(entries)):
            if all(vals[key] >= p_star for _, vals in entries[idx:]):
                crossing = entries[idx]
                break
        if crossing is not None:
            init_date, vals = crossing
            lead = (landfall_target - init_date).days
            results[tier_name] = (init_date, lead)
        else:
            results[tier_name] = None
    return results


if __name__ == "__main__":
    from district_grid_mapping import BLEND60_DISTRICTS
    surfaces = build_ditwah_cal_surface_v2(verbose=True)
    landfall = datetime(2025, 11, 27)

    print(f"{'District':<14}{'T1(p=.50)':<16}{'T2(p=.30)':<16}{'T3(p=.10)':<16}")
    leads = {tier: [] for tier in TIER_DEFS}
    for d in BLEND60_DISTRICTS:
        if d not in surfaces:
            print(f"{d:<14} NOT COVERED")
            continue
        crossings = tier_crossing_dates(surfaces[d], landfall)
        row = f"{d:<14}"
        for tier in ["T1_Hazard", "T2_Impact", "T3_DisasterMgmt"]:
            c = crossings[tier]
            if c is None:
                row += f"{'none':<16}"
            else:
                init_date, lead = c
                leads[tier].append(lead)
                row += f"{str(lead)+'d ('+init_date.strftime('%d %b')+')':<16}"
        print(row)

    print("\nMean advance warning (days before landfall):")
    for tier in ["T1_Hazard", "T2_Impact", "T3_DisasterMgmt"]:
        arr = leads[tier]
        if arr:
            print(f"  {tier}: n={len(arr)}  mean={np.mean(arr):.1f}d  min={min(arr)}  max={max(arr)}")
        else:
            print(f"  {tier}: no sustained crossings")

    print("\n--- Ratnapura raw vs tapered-smoothed CAL trajectory (target=2025-11-27) ---")
    entries = sorted(
        [(init, vals) for (init, target), vals in surfaces["Ratnapura"].items() if target == landfall],
        key=lambda x: x[0],
    )
    for init, vals in entries:
        print(f"  init={init.date()} lead={vals['lead']:2d}d  "
              f"P(>=Amber)={vals['P_Amber']:.3f}  P(>=Red)={vals['P_Red']:.3f}")

    print("\n--- Trincomalee: 23 November entry (lead=4d), full category vector ---")
    entries_t = {init: vals for (init, target), vals in surfaces["Trincomalee"].items() if target == landfall}
    target_init = datetime(2025, 11, 23)
    if target_init in entries_t:
        v = entries_t[target_init]
        p_yellow_cum, p_amber_cum, p_red_cum = v["P_Yellow"], v["P_Amber"], v["P_Red"]
        p_green = 1 - p_yellow_cum
        p_yellow_only = p_yellow_cum - p_amber_cum
        p_amber_only = p_amber_cum - p_red_cum
        p_red_only = p_red_cum
        print(f"  Per-category: Green={p_green:.3f} Yellow={p_yellow_only:.3f} "
              f"Amber={p_amber_only:.3f} Red={p_red_only:.3f}")
