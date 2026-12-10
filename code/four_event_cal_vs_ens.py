"""
The real, four-event (Ditwah + MANDOUS + BUREVI + GAJA) leave-one-event-
out CAL-vs-ENS verification -- the empirical answer to "what can we say
about CAL vs raw ENS" that neither the paper nor our earlier Ditwah-only
analysis could give (no other event existed yet to fit a calibration
model out-of-sample against).

CAL model here = isotonic regression mapping raw ENS exceedance
fraction -> calibrated probability, fit on POOLED (raw_ens_fraction,
observed_exceedance) pairs from the training events only. This is
exactly the paper's own stated CAL definition (Section 4.1: "CAL maps
ensemble proportions to calibrated probabilities through isotonic
regression, minimising the Brier score over the training record") --
just finally tested out-of-sample across independent events, which
neither the paper's Section 9 (single-event) nor Section 10 (raw-ENS-
only) analysis ever did.

Ground truth:
  - Ditwah: real blend60 CML+NBRI observations (already verified).
  - MANDOUS/BUREVI/GAJA: ERA5-Land, bias-corrected per the Ditwah cross-
    check (era5land_bias_correction.py) -- a real, stated assumption
    (single-event-derived correction applied to three other events), not
    a guarantee.

Thresholds: DoM operational T_A=100mm/72h (Amber), T_R=150mm/72h (Red),
applied nationally, matching the paper's own Section 9.2/10.2 definition
-- kept identical across all four events for a fair comparison.
"""
import os
from datetime import timedelta

import numpy as np

from district_grid_mapping import BLEND60_DISTRICTS, BLEND60_DISTRICTS_VERIFIED
from era5land_data_ingestion import load_era5land_hourly_district_series, window_sum as era5_window_sum
from era5land_bias_correction import apply_correction
from tigge_data_ingestion import load_tigge_event
from ditwah_verification import build_records as build_ditwah_records
from cal_ens_verification import roc_points, auc_from_roc

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DOM_AMBER_MM = 100.0
DOM_RED_MM = 150.0

HISTORICAL_EVENTS = ["mandous", "burevi", "gaja"]


def build_historical_event_records(event_name, districts=None, verbose=True):
    """72h-window forecast (TIGGE) vs observed (bias-corrected ERA5-Land)
    records for one historical event, same record shape as
    ditwah_verification.build_records: {district, target, lead,
    member_totals (51,), observed_mm}.
    """
    if districts is None:
        districts = BLEND60_DISTRICTS

    if verbose:
        print(f"  [{event_name}] loading ERA5-Land...")
    era5_path = os.path.join(_THIS_DIR, "Data", "era5land_9events", f"era5land_{event_name}_*.nc")
    # resolve the actual filename (year+month suffix varies per event)
    import glob
    matches = glob.glob(era5_path)
    if not matches:
        raise FileNotFoundError(f"no ERA5-Land file found for pattern {era5_path}")
    era5_times, era5_series_raw = load_era5land_hourly_district_series(matches[0], districts=districts)
    # Apply the bias correction once, up front, to the whole hourly series
    # (linear operation, commutes with windowed summation).
    era5_series = {d: era5_series_raw[d] * apply_correction(d, 1.0) for d in districts}

    if verbose:
        print(f"  [{event_name}] loading TIGGE ensemble...")
    init_dates, increments, step_hours = load_tigge_event(event_name, districts=districts)

    # Target boundaries: day 4 00:00 through the last full day's boundary,
    # same convention as Ditwah (skip the first 3 days -- can't compute a
    # full 72h observed window without data from before the month starts).
    first_day = init_dates[0].replace(hour=0, minute=0, second=0, microsecond=0)
    last_day = init_dates[-1].replace(hour=0, minute=0, second=0, microsecond=0)
    n_days = (last_day - first_day).days + 1
    target_boundaries = [first_day + timedelta(days=d) for d in range(3, n_days + 1)]

    records = []
    for d in districts:
        if d not in increments:
            continue  # zero-coverage district (shouldn't happen at TIGGE native res, but guard anyway)
        obs_series_d = era5_series[d]
        observed_by_target = {}
        for T in target_boundaries:
            try:
                observed_by_target[T] = era5_window_sum(era5_times, obs_series_d, T)
            except ValueError:
                observed_by_target[T] = None

        inc_d = increments[d]  # (n_init, 51, 40)
        for i, init_date in enumerate(init_dates):
            valid_times = [init_date + timedelta(hours=float(h)) for h in step_hours]
            for T in target_boundaries:
                lead = (T - init_date).days
                if lead < 1 or lead > 10:  # TIGGE archive only goes to 240h = 10 days
                    continue
                if observed_by_target[T] is None:
                    continue
                window_start = T - timedelta(hours=72)
                fcst_mask = np.array([(vt > max(window_start, init_date)) and (vt <= T) for vt in valid_times])
                if not fcst_mask.any():
                    continue
                fcst_sum = inc_d[i][:, fcst_mask].sum(axis=1)  # (51,)

                obs_fill = 0.0
                if window_start < init_date:
                    try:
                        obs_fill = era5_window_sum(era5_times, obs_series_d, min(init_date, T)) - \
                                   (era5_window_sum(era5_times, obs_series_d, window_start, window_hours=0)
                                    if False else 0.0)
                        # simpler: sum obs hourly values strictly between window_start and init_date
                        obs_fill = _era5_sum_between(era5_times, obs_series_d, window_start, init_date)
                    except ValueError:
                        continue

                records.append({
                    "district": d, "target": T, "lead": lead,
                    "member_totals": fcst_sum + obs_fill,
                    "observed_mm": observed_by_target[T],
                })
    if verbose:
        print(f"  [{event_name}] {len(records)} records")
    return records


def _era5_sum_between(times, series, start, end):
    total = 0.0
    for t, v in zip(times, series):
        if start < t <= end:
            total += v
    return total


def isotonic_cal_fit_predict(train_prob, train_obs, test_prob):
    """Fit isotonic regression (monotonic calibration) on training
    (raw_ens_fraction, observed_binary) pairs, predict calibrated
    probabilities for test_prob. Matches the paper's own stated CAL
    definition (isotonic regression minimising Brier score over the
    training record)."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(train_prob, train_obs)
    return iso.predict(test_prob)


def run_leave_one_event_out(threshold_mm, label, districts=None, verbose=True):
    # Default changed 2026-07-16: BLEND60_DISTRICTS_VERIFIED (19 districts),
    # not the full 25. Confirmed (David) that Jaffna, Kilinochchi, Mannar,
    # Mullaitivu, Puttalam, Vavuniya show exactly 0.0mm in every hour of the
    # real blend60 NetCDF source for all of November 2025 -- a station/
    # telecom coverage gap, not real weather. These 6 districts had been
    # silently included before, contributing 24% of the pooled sample and
    # materially distorting both the fitted CAL calibration curve (trained
    # in part on fake always-zero outcomes) and the reported Brier/POD/FAR
    # (see four_event_cal_vs_ens_results.md for the full before/after).
    # Pass districts=BLEND60_DISTRICTS explicitly to reproduce the old
    # (contaminated) numbers if ever needed for comparison.
    if districts is None:
        districts = BLEND60_DISTRICTS_VERIFIED

    print(f"\n{'='*70}\n{label}\n{'='*70}")

    print("Building Ditwah records (real blend60 ground truth)...")
    ditwah_records = build_ditwah_records(districts=districts, verbose=False)

    event_data = {"ditwah": ditwah_records}
    for ev in HISTORICAL_EVENTS:
        event_data[ev] = build_historical_event_records(ev, districts=districts, verbose=verbose)

    all_events = ["ditwah"] + HISTORICAL_EVENTS
    pooled_predictions = []  # (event, district, lead, ens_prob, cal_prob, observed_binary)

    for held_out in all_events:
        train_events = [e for e in all_events if e != held_out]
        train_prob, train_obs = [], []
        for e in train_events:
            for r in event_data[e]:
                p = float(np.mean(r["member_totals"] >= threshold_mm))
                o = 1 if r["observed_mm"] >= threshold_mm else 0
                train_prob.append(p)
                train_obs.append(o)
        train_prob = np.array(train_prob)
        train_obs = np.array(train_obs)

        test_records = event_data[held_out]
        test_ens_prob = np.array([float(np.mean(r["member_totals"] >= threshold_mm)) for r in test_records])
        test_obs = np.array([1 if r["observed_mm"] >= threshold_mm else 0 for r in test_records])
        test_cal_prob = isotonic_cal_fit_predict(train_prob, train_obs, test_ens_prob)

        for r, p_ens, p_cal, obs in zip(test_records, test_ens_prob, test_cal_prob, test_obs):
            pooled_predictions.append({
                "event": held_out, "district": r["district"], "lead": r["lead"],
                "ens_prob": p_ens, "cal_prob": p_cal, "observed": obs,
            })

    return pooled_predictions


def summarize(pooled, prob_key, label):
    p = np.array([r[prob_key] for r in pooled])
    obs = np.array([r["observed"] for r in pooled])
    brier = float(np.mean((p - obs) ** 2))
    roc = roc_points(p, obs)
    auc = auc_from_roc(roc["POFD"], roc["POD"])
    warn = p > 0.5
    hits = np.sum(warn & (obs == 1)); misses = np.sum((~warn) & (obs == 1))
    fa = np.sum(warn & (obs == 0)); cn = np.sum((~warn) & (obs == 0))
    pod = hits / (hits + misses) if (hits + misses) > 0 else float("nan")
    far = fa / (fa + hits) if (fa + hits) > 0 else float("nan")
    print(f"{label:<10} n={len(pooled):5d}  obs_rate={obs.mean():.3f}  Brier={brier:.4f}  "
          f"AUC={auc:.3f}  POD={pod:.3f}  FAR={far:.3f}")
    return {"brier": brier, "auc": auc, "pod": pod, "far": far}


if __name__ == "__main__":
    for threshold_mm, label in [(DOM_AMBER_MM, "DoM Amber (100mm/72h)"), (DOM_RED_MM, "DoM Red (150mm/72h)")]:
        pooled = run_leave_one_event_out(threshold_mm, label, verbose=True)
        print(f"\n--- Pooled results across all 4 held-out folds ({label}) ---")
        summarize(pooled, "ens_prob", "ENS")
        summarize(pooled, "cal_prob", "CAL")

        print("\nPer-event breakdown:")
        for ev in ["ditwah"] + HISTORICAL_EVENTS:
            sub = [r for r in pooled if r["event"] == ev]
            summarize(sub, "ens_prob", f"ENS/{ev}")
            summarize(sub, "cal_prob", f"CAL/{ev}")
