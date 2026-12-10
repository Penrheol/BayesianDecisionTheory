"""
Ditwah-only interim verification: real ECMWF IFS ENS operational forecasts
(november_2025/) vs real blend60 CML+NBRI district rainfall observations,
for all 25 Sri Lanka districts, November 2025.

Runs the comparison TWICE, per the user's explicit request:
  (1) DoM operational thresholds: T_A=100mm/72h (Amber), T_R=150mm/72h
      (Red) -- fixed nationally, as stated in the Ditwah paper
      Section 9.2/10.2.
  (2) Per-district P95 of the district's own November 2025 blend60 record
      -- a locally-adaptive alternative, flagged as a 30-day sample, not
      true long-run climatology.

This is NOT the full 9-event CAL-vs-ENS design (that still needs the
9-event TIGGE archive + long station record). This is the interim,
single-event (Ditwah) check using only CLIM-free forecast (ENS) data,
since there is no other event to pool a CAL contingency table from yet.

No synthetic data is used anywhere in this script.
"""
import os
import pickle
from datetime import timedelta

import numpy as np

from district_grid_mapping import BLEND60_DISTRICTS
from ditwah_data_ingestion import (
    INIT_DATES, TARGET_BOUNDARIES,
    load_blend60_hourly_series, obs_window_sum,
    load_forecast_increments, forecast_72h_totals,
)
from cal_ens_verification import roc_points, auc_from_roc, relative_value

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_THIS_DIR, "ditwah_verification_cache.pkl")

DOM_AMBER_MM = 100.0
DOM_RED_MM = 150.0


def build_forecast_cache(districts=None, verbose=True):
    """Load all 30 initializations' district-average deaccumulated
    increments once, and cache to disk (this is the expensive I/O step:
    30 x (cf + 50-member pf) netCDF files)."""
    if districts is None:
        districts = BLEND60_DISTRICTS

    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            cached = pickle.load(f)
        if set(cached["districts"]) >= set(districts):
            if verbose:
                print(f"Using cached forecast increments ({CACHE_PATH})")
            return cached

    if verbose:
        print(f"Loading {len(INIT_DATES)} initializations x {len(districts)} districts "
              f"(cf + 50 pf members each) -- this reads all 60 raw files...")

    all_increments = {}   # {init_date: {district: (51,60) array}}
    all_valid_times = {}  # {init_date: [60 datetimes]}
    for i, init_date in enumerate(INIT_DATES):
        valid_times, increments = load_forecast_increments(init_date, districts=districts)
        all_increments[init_date] = increments
        all_valid_times[init_date] = valid_times
        if verbose and (i + 1) % 10 == 0:
            print(f"  loaded {i + 1}/{len(INIT_DATES)} initializations")

    cached = {"districts": districts, "increments": all_increments, "valid_times": all_valid_times}
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cached, f)
    if verbose:
        print(f"Cached to {CACHE_PATH}")
    return cached


def build_records(districts=None, verbose=True):
    """Assemble, for every (district, target_boundary, lead) combination
    with a valid forecast, the ensemble member 72h-total array and the
    real observed 72h total.

    Returns:
        list of dicts: {district, target, lead, member_totals (51,), observed_mm}
    """
    if districts is None:
        districts = BLEND60_DISTRICTS

    if verbose:
        print("Loading blend60 hourly observation series (all districts)...")
    obs_times, obs_series = load_blend60_hourly_series(districts=districts)

    cache = build_forecast_cache(districts=districts, verbose=verbose)

    records = []
    for district in districts:
        obs_series_d = obs_series[district]
        # Real observed 72h total at every target boundary (independent of any forecast).
        observed_by_target = {T: obs_window_sum(obs_times, obs_series_d, T) for T in TARGET_BOUNDARIES}

        for init_date in INIT_DATES:
            valid_times = cache["valid_times"][init_date]
            increments_d = cache["increments"][init_date][district]
            for T in TARGET_BOUNDARIES:
                lead = (T - init_date).days
                if lead < 1 or lead > 15:
                    continue
                member_totals = forecast_72h_totals(
                    valid_times, increments_d, init_date, T, obs_times, obs_series_d
                )
                if member_totals is None:
                    continue
                records.append({
                    "district": district,
                    "target": T,
                    "lead": lead,
                    "member_totals": member_totals,       # (51,) mm
                    "observed_mm": observed_by_target[T], # real observed mm
                })
    if verbose:
        print(f"Assembled {len(records)} (district, target, lead) forecast-observation records")
    return records


def per_district_p95(records, districts=None):
    """P95 of each district's real November 2025 blend60 72h-total series
    (deduplicated across target boundaries, since observed_mm doesn't
    depend on lead)."""
    if districts is None:
        districts = BLEND60_DISTRICTS
    by_district = {d: {} for d in districts}
    for r in records:
        by_district[r["district"]][r["target"]] = r["observed_mm"]
    return {d: float(np.percentile(list(vals.values()), 95)) for d, vals in by_district.items()}


def evaluate(records, threshold_fn, label, districts=None):
    """threshold_fn(district) -> mm threshold. Computes, per district and
    pooled, the forecast probability of exceedance vs real observed
    exceedance, then Brier score / ROC-AUC / POD-FAR at p*=0.5, plus the
    same lead-binned.

    Returns a dict of results for downstream reporting.
    """
    if districts is None:
        districts = BLEND60_DISTRICTS

    forecast_prob = []
    observed_binary = []
    leads = []
    district_labels = []
    for r in records:
        thr = threshold_fn(r["district"])
        p = float(np.mean(r["member_totals"] >= thr))
        obs = 1 if r["observed_mm"] >= thr else 0
        forecast_prob.append(p)
        observed_binary.append(obs)
        leads.append(r["lead"])
        district_labels.append(r["district"])

    forecast_prob = np.array(forecast_prob)
    observed_binary = np.array(observed_binary)
    leads = np.array(leads)

    brier = float(np.mean((forecast_prob - observed_binary) ** 2))
    roc = roc_points(forecast_prob, observed_binary)
    auc = auc_from_roc(roc["POFD"], roc["POD"])

    # POD/FAR at the fixed Tier-1 style operating point p*=0.5
    warn = forecast_prob > 0.5
    hits = np.sum(warn & (observed_binary == 1))
    misses = np.sum((~warn) & (observed_binary == 1))
    false_alarms = np.sum(warn & (observed_binary == 0))
    correct_neg = np.sum((~warn) & (observed_binary == 0))
    pod = hits / (hits + misses) if (hits + misses) > 0 else float("nan")
    far_ratio = false_alarms / (false_alarms + hits) if (false_alarms + hits) > 0 else float("nan")
    pofd = false_alarms / (false_alarms + correct_neg) if (false_alarms + correct_neg) > 0 else float("nan")

    n_obs_events = int(observed_binary.sum())
    n_total = len(observed_binary)

    print(f"\n=== {label} ===")
    print(f"n records: {n_total}, observed exceedances: {n_obs_events} ({100*n_obs_events/n_total:.1f}%)")
    print(f"Brier score: {brier:.4f}")
    print(f"ROC AUC: {auc:.3f}")
    print(f"At p*=0.5: POD={pod:.3f}  FAR(ratio)={far_ratio:.3f}  POFD(rate)={pofd:.3f}  "
          f"(hits={hits}, misses={misses}, false_alarms={false_alarms}, correct_neg={correct_neg})")

    print("\nBy lead time:")
    for lo, hi in [(1, 2), (3, 4), (5, 7), (8, 10), (11, 15)]:
        m = (leads >= lo) & (leads <= hi)
        if m.sum() == 0:
            continue
        b = float(np.mean((forecast_prob[m] - observed_binary[m]) ** 2))
        n_events = int(observed_binary[m].sum())
        print(f"  lead {lo}-{hi}d: n={m.sum():4d}  obs_exceedances={n_events:3d}  Brier={b:.4f}  "
              f"mean_fcst_p={forecast_prob[m].mean():.3f}  obs_freq={observed_binary[m].mean():.3f}")

    return {
        "forecast_prob": forecast_prob, "observed_binary": observed_binary, "leads": leads,
        "district": np.array(district_labels), "brier": brier, "auc": auc,
        "pod": pod, "far_ratio": far_ratio, "pofd": pofd,
    }


if __name__ == "__main__":
    records = build_records(verbose=True)

    print("\n" + "=" * 70)
    print("RUN 1: DoM operational thresholds (T_A=100mm/72h, T_R=150mm/72h, national)")
    print("=" * 70)
    res_dom_amber = evaluate(records, lambda d: DOM_AMBER_MM, "DoM Amber (100mm/72h, all districts)")
    res_dom_red = evaluate(records, lambda d: DOM_RED_MM, "DoM Red (150mm/72h, all districts)")

    print("\n" + "=" * 70)
    print("RUN 2: Per-district P95 of November 2025 blend60 record")
    print("=" * 70)
    p95_thresholds = per_district_p95(records)
    print("P95 thresholds by district (mm/72h):")
    for d, v in sorted(p95_thresholds.items(), key=lambda x: -x[1]):
        print(f"  {d:<15}{v:>8.1f}")
    res_p95 = evaluate(records, lambda d: p95_thresholds[d], "Per-district P95 (Nov 2025 sample)")
