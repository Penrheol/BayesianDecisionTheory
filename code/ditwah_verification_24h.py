"""
Section 8.9 / Figure 7 recomputation: ECMWF ENS 24-hour rainfall forecast
verification against real CML+NBRI blend60 observations, Ratnapura and
Kegalle, November 2025.

Purpose: Figure 7 (v52) has no backing script anywhere in this project
(confirmed by search -- see PROJECT_INVENTORY.md / CLAUDE.md). This script
rebuilds the same analysis from real data only, at leads +1/+2/+3 days, to
check whether the paper's stated finding -- "62% (18 of 30 days) Amber
exceedance, identical for both districts" -- reproduces.

Real data only, reusing existing loaders:
  - ditwah_data_ingestion.load_blend60_hourly_series / obs_window_sum
    (real CML+NBRI district rainfall, Nov 2025)
  - ditwah_data_ingestion.load_forecast_increments (real ECMWF IFS ENS
    operational forecast, 0.1 deg, cf+50pf, 30 daily initializations)

Day-boundary convention (explicit, since this is exactly the kind of
choice that shifted results in the earlier 72h interim check): a "day"
here is the hour-ending window (D 01:00, D+1 00:00] in the blend60
timestamp convention, i.e. day index d covers real-clock Nov(d+1) 01:00
through Nov(d+2) 00:00. This is one specific, defensible convention, not
necessarily the one used to build the original Figure 7 -- shifting the
day boundary by a few hours (e.g. to local Sri Lanka time, UTC+5:30)
could move any single day's total across a threshold and change counts
by about +/-1. Flagged, not resolved.

Thresholds: two real, non-fabricated options are reported side by side,
since the exact mm values used for the original Figure 7 are not
independently confirmed from any source in this project:
  (a) "figure-read" thresholds -- the approximate dashed-line values
      visible on the embedded Figure 7 image (Ratnapura Amber=14mm/
      Red=24mm; Kegalle Amber=13mm/Red=23mm). Read directly off the
      image, not derived from a documented formula -- reported for
      direct comparison against the existing figure, explicitly labelled
      as approximate.
  (b) per-district P80/P95 of the real 30-day Nov-2025 blend60 24h
      series itself -- a fully transparent, real-data-derived
      alternative, consistent with the paper's own stated fallback
      methodology (Section 5.1: "Where agency-defined thresholds are not
      available, climatological percentiles ... provide a
      self-consistent alternative").

No synthetic data anywhere in this script.
"""
import numpy as np
from datetime import timedelta

from ditwah_data_ingestion import (
    NOV_START, INIT_DATES,
    load_blend60_hourly_series, obs_window_sum, obs_window_sum_between,
    load_forecast_increments,
)
from cal_ens_verification import roc_points, auc_from_roc

DISTRICTS = ["Ratnapura", "Kegalle"]
WINDOW_HOURS = 24
LEADS = [1, 2, 3]

# 30 full 24h target boundaries: Nov2 00:00 .. Dec1 00:00 (each needs 24h
# of real blend60 obs ending at that boundary -- all fully covered, no
# October data required, unlike the 72h case).
TARGET_BOUNDARIES_24H = [NOV_START + timedelta(days=d) for d in range(1, 31)]

FIGURE_READ_THRESHOLDS = {
    "Ratnapura": {"Amber": 14.0, "Red": 24.0},
    "Kegalle": {"Amber": 13.0, "Red": 23.0},
}

TC_PERIOD_START = NOV_START + timedelta(days=22)  # 23 Nov 00:00


def forecast_window_totals(valid_times, increments_district, init_date, target_boundary,
                            obs_times, obs_series_district, window_hours=WINDOW_HOURS):
    """Same logic as ditwah_data_ingestion.forecast_72h_totals, generalised
    to an arbitrary window length."""
    lead_days = (target_boundary - init_date).days
    if lead_days < 1 or lead_days > 15:
        return None
    window_start = target_boundary - timedelta(hours=window_hours)
    fcst_mask = np.array([(vt > max(window_start, init_date)) and (vt <= target_boundary)
                           for vt in valid_times])
    fcst_sum = increments_district[:, fcst_mask].sum(axis=1)
    obs_fill = 0.0
    if window_start < init_date:
        obs_fill = obs_window_sum_between(obs_times, obs_series_district, window_start, init_date)
    return fcst_sum + obs_fill


def build_records(district, obs_times, obs_series_d, fcst_cache):
    """For each target boundary and each lead in {1,2,3}, assemble the
    51-member forecast total and the real observed 24h total.
    fcst_cache: dict {init_date: (valid_times, increments_dict)} shared
    across districts/targets so each of the 30 forecast files is only
    read from disk once."""
    records = []
    observed_by_target = {T: obs_window_sum(obs_times, obs_series_d, T, window_hours=WINDOW_HOURS)
                           for T in TARGET_BOUNDARIES_24H}

    for T in TARGET_BOUNDARIES_24H:
        for lead in LEADS:
            init_date = T - timedelta(days=lead)
            if init_date not in INIT_DATES:
                continue
            if init_date not in fcst_cache:
                fcst_cache[init_date] = load_forecast_increments(init_date, districts=DISTRICTS)
            valid_times, increments = fcst_cache[init_date]
            member_totals = forecast_window_totals(
                valid_times, increments[district], init_date, T, obs_times, obs_series_d
            )
            if member_totals is None:
                continue
            records.append({
                "target": T, "lead": lead,
                "member_totals": member_totals,
                "observed_mm": observed_by_target[T],
            })
    return records, observed_by_target


def evaluate(records, thr, label):
    forecast_prob = np.array([float(np.mean(r["member_totals"] >= thr)) for r in records])
    observed_binary = np.array([1 if r["observed_mm"] >= thr else 0 for r in records])
    leads = np.array([r["lead"] for r in records])
    targets = np.array([r["target"] for r in records])

    brier = float(np.mean((forecast_prob - observed_binary) ** 2))
    roc = roc_points(forecast_prob, observed_binary)
    auc = auc_from_roc(roc["POFD"], roc["POD"])

    warn = forecast_prob > 0.5
    hits = int(np.sum(warn & (observed_binary == 1)))
    misses = int(np.sum((~warn) & (observed_binary == 1)))
    fa = int(np.sum(warn & (observed_binary == 0)))
    cn = int(np.sum((~warn) & (observed_binary == 0)))
    pod = hits / (hits + misses) if (hits + misses) else float("nan")
    far_ratio = fa / (fa + hits) if (fa + hits) else float("nan")

    pre_tc = targets < TC_PERIOD_START
    tc = ~pre_tc

    print(f"\n=== {label} (threshold={thr}mm, n={len(records)}) ===")
    print(f"Brier={brier:.4f}  AUC={auc:.3f}  POD(p*=.5)={pod:.3f}  FAR_ratio(p*=.5)={far_ratio:.3f}")
    print(f"Mean forecast P, pre-TC (1-22 Nov): {forecast_prob[pre_tc].mean():.3f}   "
          f"TC period (23-30 Nov): {forecast_prob[tc].mean():.3f}")
    print(f"Observed freq,  pre-TC: {observed_binary[pre_tc].mean():.3f}   "
          f"TC period: {observed_binary[tc].mean():.3f}")

    # reliability, low-forecast-probability bin (P<0.20), matching the
    # paper's "when ENS assigned P(>=Amber) below 0.20" reliability claim
    low = forecast_prob < 0.20
    if low.sum() > 0:
        print(f"Reliability: P(fcst)<0.20 bin -> n={low.sum()}, "
              f"observed freq={observed_binary[low].mean():.3f}")

    return dict(brier=brier, auc=auc, pod=pod, far_ratio=far_ratio,
                forecast_prob=forecast_prob, observed_binary=observed_binary)


def exceedance_summary(observed_by_target, thr, district, cat):
    vals = np.array(list(observed_by_target.values()))
    n = len(vals)
    n_exceed = int((vals >= thr).sum())
    print(f"{district} {cat} (>= {thr}mm, n={n} days): observed exceedance = "
          f"{n_exceed}/{n} = {100*n_exceed/n:.1f}%")
    return n_exceed, n


if __name__ == "__main__":
    print("=" * 78)
    print("24h ENS-vs-blend60 verification, Ratnapura & Kegalle, Nov 2025")
    print("Real data only. Recomputing to check Section 8.9 / Figure 7 (v52).")
    print("=" * 78)

    obs_times, obs_series = load_blend60_hourly_series(districts=DISTRICTS)

    fcst_cache = {}
    all_records = {}
    all_observed = {}
    for d in DISTRICTS:
        print(f"\nLoading forecast/obs records for {d}...")
        records, observed_by_target = build_records(d, obs_times, obs_series[d], fcst_cache)
        all_records[d] = records
        all_observed[d] = observed_by_target
        print(f"  {len(records)} (target, lead) forecast-obs pairs assembled")

    print("\n" + "=" * 78)
    print("PART 1: observed 24h exceedance rate (raw counts, no forecast involved)")
    print("=" * 78)
    for d in DISTRICTS:
        for cat, thr in FIGURE_READ_THRESHOLDS[d].items():
            exceedance_summary(all_observed[d], thr, d, f"{cat} (figure-read {thr}mm)")

    print("\n" + "=" * 78)
    print("PART 2: per-district real climatological percentiles (Nov 2025 sample, n=30)")
    print("=" * 78)
    pct_thresholds = {}
    for d in DISTRICTS:
        vals = np.array(list(all_observed[d].values()))
        p80, p95 = float(np.percentile(vals, 80)), float(np.percentile(vals, 95))
        pct_thresholds[d] = {"P80": p80, "P95": p95}
        print(f"{d}: P80={p80:.1f}mm  P95={p95:.1f}mm  "
              f"(min={vals.min():.1f} max={vals.max():.1f} mean={vals.mean():.1f})")

    print("\n" + "=" * 78)
    print("PART 3: forecast verification at figure-read thresholds")
    print("=" * 78)
    for d in DISTRICTS:
        for cat, thr in FIGURE_READ_THRESHOLDS[d].items():
            evaluate(all_records[d], thr, f"{d} {cat}")

    print("\n" + "=" * 78)
    print("PART 4: forecast verification at real P80/P95 climatological thresholds")
    print("=" * 78)
    for d in DISTRICTS:
        for cat, thr in pct_thresholds[d].items():
            evaluate(all_records[d], thr, f"{d} {cat}")
