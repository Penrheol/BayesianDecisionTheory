"""
Test whether smoothing the RAW ensemble fraction across nearby
initialization dates (before isotonic calibration) reduces the erratic
day-to-day trajectory noise identified in the Ratnapura CAL trajectory
(a dip to P(>=Red)=0.07 at 14 Nov sandwiched between much higher values
on either side) -- while checking, not assuming, that this doesn't cost
real out-of-sample skill.

Design: for each (event, district, target), gather every record across
all available leads, sort by initialisation date, and replace each
day's raw exceedance fraction with a centred rolling mean over a window
of W consecutive initialisations (edge days use whatever's available,
i.e. a shrinking window at the boundary -- real data only, no padding
with invented values). Refit the same cumulative isotonic CAL + PAVA
projection pipeline on these smoothed fractions, using the same real
leave-one-event-out discipline, and compare Brier/AUC against the
unsmoothed CAL on the same held-out data.

This is a genuine methodological test, not a cosmetic filter: if
smoothing hurts real out-of-sample Brier score, that's evidence the
"noise" being smoothed away is actually informative signal, and the
erratic trajectory should be reported as-is rather than papered over.
"""
from collections import defaultdict

import numpy as np
from sklearn.isotonic import isotonic_regression

from district_grid_mapping import BLEND60_DISTRICTS
from four_category_calibration import (
    load_all_event_records, CUM_THRESHOLDS, HISTORICAL_EVENTS, summarize,
)
from four_event_cal_vs_ens import isotonic_cal_fit_predict
from cal_ens_verification import roc_points, auc_from_roc


def add_smoothed_fraction(records, thresh_name, thresh_mm, window, causal=True):
    """In place: adds record['smoothed_frac'][thresh_name] = rolling mean
    of the raw exceedance fraction across nearby initialisations for the
    same (event, district, target).

    causal=True (the only mode that is honestly operationally deployable):
    the window at initialisation date t only includes t and EARLIER
    initialisations (i.e. equal-or-longer leads) -- never later
    initialisations with shorter lead, which represent information not
    yet available at forecast time t. A centred window was tried first
    and produced monotonically improving skill with no plateau all the
    way out to a 15-day window -- the signature of look-ahead leakage,
    not genuine noise reduction -- so centred smoothing is kept here
    (causal=False) only for that documented comparison, not for any
    result reported as a real forecast improvement."""
    groups = defaultdict(list)
    for r in records:
        key = (r.get("event"), r["district"], r["target"])
        groups[key].append(r)

    for key, group in groups.items():
        group.sort(key=lambda r: r["lead"], reverse=True)  # descending lead == ascending init date
        raw = np.array([float(np.mean(r["member_totals"] >= thresh_mm)) for r in group])
        n = len(raw)
        smoothed = np.zeros(n)
        for i in range(n):
            if causal:
                lo, hi = max(0, i - window + 1), i + 1  # only i and earlier (longer-or-equal lead)
            else:
                half = window // 2
                lo, hi = max(0, i - half), min(n, i + half + 1)
            smoothed[i] = raw[lo:hi].mean()
        for r, s in zip(group, smoothed):
            r.setdefault("smoothed_frac", {})[thresh_name] = float(s)


def add_tapered_smoothed_fraction(records, thresh_name, thresh_mm, w_max, lead_max=15):
    """Causal (trailing-only) smoothing with a LEAD-DEPENDENT window
    width: window(lead) tapers linearly from w_max at lead=lead_max down
    to 1 (no smoothing at all) at lead=1. Rationale: long-lead ensemble
    fractions are noisier / less informative (more days of independent
    perturbed-initial-condition spread to average over), short-lead
    fractions are the most accurate part of the forecast and should be
    trusted directly, not diluted by averaging in older, longer-lead
    information. Still strictly causal -- only earlier (equal-or-longer
    lead) initialisations are ever included."""
    groups = defaultdict(list)
    for r in records:
        key = (r.get("event"), r["district"], r["target"])
        groups[key].append(r)

    for key, group in groups.items():
        group.sort(key=lambda r: r["lead"], reverse=True)  # descending lead == ascending init date
        raw = np.array([float(np.mean(r["member_totals"] >= thresh_mm)) for r in group])
        n = len(raw)
        smoothed = np.zeros(n)
        for i in range(n):
            lead = group[i]["lead"]
            w = max(1, round(1 + (w_max - 1) * (lead - 1) / max(lead_max - 1, 1)))
            lo, hi = max(0, i - w + 1), i + 1
            smoothed[i] = raw[lo:hi].mean()
        for r, s in zip(group, smoothed):
            r.setdefault("smoothed_frac", {})[thresh_name] = float(s)


def run_smoothed_comparison(window, districts=None, verbose=True):
    if districts is None:
        districts = BLEND60_DISTRICTS
    event_data = load_all_event_records(districts=districts, verbose=verbose)
    all_events = ["ditwah"] + HISTORICAL_EVENTS

    # tag every record with its event name (needed for grouping) and add smoothed fractions
    for e in all_events:
        for r in event_data[e]:
            r["event"] = e
        for name, thresh in CUM_THRESHOLDS.items():
            add_smoothed_fraction(event_data[e], name, thresh, window)

    pooled = {name: [] for name in CUM_THRESHOLDS}
    for held_out in all_events:
        train_events = [e for e in all_events if e != held_out]
        train_records = [r for e in train_events for r in event_data[e]]
        test_records = event_data[held_out]

        cal_smooth = {}
        cal_unsmoothed = {}
        for name, thresh in CUM_THRESHOLDS.items():
            train_prob_smooth = np.array([r["smoothed_frac"][name] for r in train_records])
            train_prob_raw = np.array([float(np.mean(r["member_totals"] >= thresh)) for r in train_records])
            train_obs = np.array([1 if r["observed_mm"] >= thresh else 0 for r in train_records])
            test_prob_smooth = np.array([r["smoothed_frac"][name] for r in test_records])
            test_prob_raw = np.array([float(np.mean(r["member_totals"] >= thresh)) for r in test_records])

            cal_smooth[name] = isotonic_cal_fit_predict(train_prob_smooth, train_obs, test_prob_smooth)
            cal_unsmoothed[name] = isotonic_cal_fit_predict(train_prob_raw, train_obs, test_prob_raw)

        # PAVA cross-threshold projection for both
        triples_s = np.stack([cal_smooth["Yellow"], cal_smooth["Amber"], cal_smooth["Red"]], axis=1)
        proj_s = np.array([isotonic_regression(row, increasing=False) for row in triples_s])
        triples_u = np.stack([cal_unsmoothed["Yellow"], cal_unsmoothed["Amber"], cal_unsmoothed["Red"]], axis=1)
        proj_u = np.array([isotonic_regression(row, increasing=False) for row in triples_u])

        for name_idx, name in enumerate(["Yellow", "Amber", "Red"]):
            obs = np.array([1 if r["observed_mm"] >= CUM_THRESHOLDS[name] else 0 for r in test_records])
            for i, r in enumerate(test_records):
                pooled[name].append({
                    "event": held_out, "district": r["district"], "lead": r["lead"],
                    "cal_smooth": float(proj_s[i, name_idx]), "cal_unsmoothed": float(proj_u[i, name_idx]),
                    "observed": int(obs[i]),
                })
    return pooled, event_data


if __name__ == "__main__":
    for window in [3, 5]:
        print(f"\n{'#'*70}\nSmoothing window = {window} initializations\n{'#'*70}")
        pooled, event_data = run_smoothed_comparison(window, verbose=(window == 3))
        for name in ["Yellow", "Amber", "Red"]:
            print(f"\n=== {name} ===")
            summarize(pooled[name], "cal_unsmoothed", "CAL (unsmoothed)")
            summarize(pooled[name], "cal_smooth", f"CAL (smoothed w={window})")

        # Ratnapura trajectory check, Ditwah held out, landfall target
        from datetime import datetime
        landfall = datetime(2025, 11, 27)
        ratna_amber = [r for r in event_data["ditwah"] if r["district"] == "Ratnapura" and r["target"] == landfall]
        ratna_amber.sort(key=lambda r: r["lead"], reverse=True)
        print(f"\nRatnapura P(>=Red) raw fraction vs smoothed fraction (window={window}), target=2025-11-27:")
        for r in ratna_amber:
            raw = float(np.mean(r["member_totals"] >= CUM_THRESHOLDS["Red"]))
            print(f"  lead={r['lead']:2d}d  raw_frac={raw:.3f}  smoothed_frac={r['smoothed_frac']['Red']:.3f}")
