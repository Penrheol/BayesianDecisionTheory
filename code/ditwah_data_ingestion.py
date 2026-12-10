"""
Real-data ingestion pipeline for the Ditwah-only interim verification:
extracts district-average IFS ENS forecasts and blend60 observations for
November 2025, Sri Lanka, and computes forecast/observed 72-hour
accumulated-rainfall exceedance pairs -- the input needed for
cal_ens_verification.py's roc_points/relative_value/Brier functions.

Data sources (all real, no synthetic data):
  - Data/november_2025/tp_YYYY-MM-DD_{cf,pf}.nc: ECMWF IFS ENS operational
    forecast, 0.1 deg, control (cf) + 50 perturbed (pf) members, 6-hourly
    cumulative total precipitation (m), 15-day lead, for all 30
    initializations in November 2025. Verified: tp is monotonically
    non-decreasing in time within each file (cumulative-since-init
    convention) -- deaccumulated here via np.diff(..., prepend=0).
  - Data/blend60/202511/District_blend60_YYYYMMDD.nc: CML+NBRI blended
    district-average hourly rainfall (mm), 25 Sri Lanka districts, all
    30 days of November 2025 (Auckland Council product, per the
    Ditwah paper Section 9.8-9.9).
  - Data/lka_districts_geoboundaries.geojson: real district polygons
    (geoBoundaries LKA ADM2), used via district_grid_mapping.py to
    area-average the IFS ENS grid onto the same 25 districts blend60
    reports on.

72-hour accumulation convention (an explicit modelling choice, since the
paper's own text does not fully disambiguate day-boundary alignment):
for a target boundary T (always at 00:00 UTC), the "72h accumulation
ending at T" sums real hourly/6-hourly rainfall over the half-open
interval (T-72h, T]. This matches the DoM operational threshold
definition (T_A=100mm/72h, T_R=150mm/72h, Section 9.2/10.2 of the
paper) applied consistently to both the forecast and the observation
side.

For a forecast issued at init I with target boundary T at lead
L=(T-I).days:
  - If L >= 3, the entire 72h window (T-72h, T] lies within the forecast
    period (T-72h >= I), so the accumulation is computed purely from
    deaccumulated forecast increments, per member.
  - If L in {1, 2}, part of the window (T-72h, I] precedes the forecast's
    own start and is filled with REAL blend60 observed hourly rainfall
    (the same real value added to every member, since it already
    happened and is not itself a forecast quantity) -- this mirrors how
    an operational 72h check would actually be done (known-so-far
    rainfall + forecast rainfall for the remainder).
  - Target boundaries are restricted to Nov 4 00:00 UTC through Dec 1
    00:00 UTC (28 boundaries) so that the observation side's own 72h
    window is always fully covered by real blend60 data (no October
    data is available, so earlier boundaries are excluded rather than
    padded).
"""
import os
from datetime import datetime, timedelta

import netCDF4 as nc
import numpy as np

from district_grid_mapping import build_grid_masks, district_average, BLEND60_DISTRICTS

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
NOV_DIR = os.path.join(_THIS_DIR, "Data", "november_2025")
BLEND60_DIR = os.path.join(_THIS_DIR, "Data", "blend60", "202511")

NC_TIME_BASE = datetime(1900, 1, 1)
NOV_START = datetime(2025, 11, 1, 0, 0)
NOV_END = datetime(2025, 12, 1, 0, 0)  # exclusive-ish upper edge; blend60 covers up to this instant

INIT_DATES = [NOV_START + timedelta(days=d) for d in range(30)]  # Nov 1 .. Nov 30, 00:00
TARGET_BOUNDARIES = [NOV_START + timedelta(days=d) for d in range(3, 31)]  # Nov4 00:00 .. Dec1 00:00 (28)


def _decode_nc_time(var):
    """Decode the IFS ENS 'hours since 1900-01-01' time convention."""
    return [NC_TIME_BASE + timedelta(hours=int(x)) for x in var[:]]


def _decode_blend60_time(var):
    """Decode blend60's 'seconds since 1970-01-01T00:00:00+00:00' convention
    (verified via the file's own `units` attribute -- do not assume it
    matches the IFS ENS files' convention)."""
    epoch = datetime(1970, 1, 1)
    return [epoch + timedelta(seconds=int(x)) for x in var[:]]


def load_blend60_hourly_series(districts=None):
    """Build a continuous hourly district-average rainfall series (mm) for
    all of November 2025 from the 30 daily blend60 files.

    Returns:
        times: list of 720 datetimes, hour-ending timestamps from
            2025-11-01 01:00 to 2025-12-01 00:00.
        series: dict {district: np.ndarray shape (720,)} in mm.
    """
    if districts is None:
        districts = BLEND60_DISTRICTS

    all_times = []
    all_values = {d: [] for d in districts}

    for day_offset in range(30):
        date = NOV_START + timedelta(days=day_offset)
        fn = os.path.join(BLEND60_DIR, f"District_blend60_{date.strftime('%Y%m%d')}.nc")
        ds = nc.Dataset(fn)
        try:
            names = list(ds.variables["catchment_name"][:])
            times = _decode_blend60_time(ds.variables["time"])
            rd = np.asarray(ds.variables["rainfall_depth"][:])  # (25 catchment, 24 time)
            name_to_idx = {n: i for i, n in enumerate(names)}
            all_times.extend(times)
            for d in districts:
                idx = name_to_idx[d]
                all_values[d].append(rd[idx, :])
        finally:
            ds.close()

    for d in districts:
        all_values[d] = np.concatenate(all_values[d])

    assert len(all_times) == 720, f"expected 720 hourly obs, got {len(all_times)}"
    assert all_times[0] == NOV_START + timedelta(hours=1)
    assert all_times[-1] == NOV_END
    return all_times, all_values


def obs_window_sum(times, series, window_end, window_hours=72):
    """Sum of hourly obs in (window_end - window_hours, window_end], using
    the exact hour-ending timestamps built by load_blend60_hourly_series.
    Raises if the window isn't fully covered by real data."""
    window_start = window_end - timedelta(hours=window_hours)
    if window_start < NOV_START or window_end > NOV_END:
        raise ValueError(f"window ({window_start}, {window_end}] not fully covered by real blend60 data")
    t0 = times[0]
    idx_start = int((window_start - t0).total_seconds() // 3600) + 1  # first index with time > window_start
    idx_end = int((window_end - t0).total_seconds() // 3600) + 1      # exclusive
    return float(np.sum(series[idx_start:idx_end]))


def load_forecast_increments(init_date, districts=None):
    """Load one initialization's cf+pf tp fields, deaccumulate, and
    area-average onto districts.

    Returns:
        valid_times: list of 60 datetimes (init+6h ... init+360h)
        increments: dict {district: np.ndarray shape (51, 60)} in mm
            (51 = 1 control + 50 perturbed members), 6-hourly rainfall
            amounts (already deaccumulated).
    """
    if districts is None:
        districts = BLEND60_DISTRICTS
    tag = init_date.strftime("%Y-%m-%d")
    cf_path = os.path.join(NOV_DIR, f"tp_{tag}_cf.nc")
    pf_path = os.path.join(NOV_DIR, f"tp_{tag}_pf.nc")

    masks, _ = build_grid_masks(districts=districts)

    ds_cf = nc.Dataset(cf_path)
    ds_pf = nc.Dataset(pf_path)
    try:
        valid_times = _decode_nc_time(ds_cf.variables["time"])
        tp_cf = np.asarray(ds_cf.variables["tp"][:])       # (60, 71, 51) metres, cumulative
        tp_pf = np.asarray(ds_pf.variables["tp"][:])       # (60, 50, 71, 51) metres, cumulative

        # Deaccumulate along time axis (axis 0 for cf, axis 0 for pf too).
        inc_cf = np.diff(tp_cf, axis=0, prepend=np.zeros((1,) + tp_cf.shape[1:])) * 1000.0  # -> mm
        inc_pf = np.diff(tp_pf, axis=0, prepend=np.zeros((1,) + tp_pf.shape[1:])) * 1000.0  # -> mm

        increments = {}
        for d in districts:
            mask = masks[d]
            cf_series = district_average(inc_cf, mask)          # (60,)
            pf_series = district_average(inc_pf, mask)          # (60, 50) -- mask applies to last 2 dims
            # district_average collapses the lat/lon axes (last two); pf has
            # shape (time, member, lat, lon) so result is (time, member).
            members = np.concatenate([cf_series[:, None], pf_series], axis=1)  # (60, 51)
            increments[d] = members.T  # (51, 60)
        return valid_times, increments
    finally:
        ds_cf.close()
        ds_pf.close()


def forecast_72h_totals(valid_times, increments_district, init_date, target_boundary,
                         obs_times, obs_series_district):
    """72h accumulation ending at target_boundary, per ensemble member,
    for one district, from one initialization's forecast increments,
    filling any pre-forecast portion of the window with real blend60 obs.

    Returns:
        array of shape (51,) -- total mm per member, or None if the
        target_boundary is out of this forecast's valid lead range.
    """
    lead_days = (target_boundary - init_date).days
    if lead_days < 1 or lead_days > 15:
        return None

    window_start = target_boundary - timedelta(hours=72)

    # Forecast portion: sum increments with valid_time in (max(window_start, init_date), target_boundary]
    fcst_mask = [(vt > max(window_start, init_date)) and (vt <= target_boundary) for vt in valid_times]
    fcst_mask = np.array(fcst_mask)
    fcst_sum = increments_district[:, fcst_mask].sum(axis=1)  # (51,)

    # Obs-fill portion: (window_start, init_date], only if window starts before init
    obs_fill = 0.0
    if window_start < init_date:
        obs_fill = obs_window_sum_between(obs_times, obs_series_district, window_start, init_date)

    return fcst_sum + obs_fill


def obs_window_sum_between(times, series, start, end):
    """Sum of hourly obs in (start, end]. Assumes start/end within range."""
    t0 = times[0]
    idx_start = int((start - t0).total_seconds() // 3600) + 1
    idx_end = int((end - t0).total_seconds() // 3600) + 1
    idx_start = max(idx_start, 0)
    idx_end = max(idx_end, idx_start)
    return float(np.sum(series[idx_start:idx_end]))


if __name__ == "__main__":
    print("Loading blend60 hourly obs series...")
    obs_times, obs_series = load_blend60_hourly_series(districts=["Ratnapura", "Kegalle"])
    print(f"  {len(obs_times)} hourly obs, {obs_times[0]} .. {obs_times[-1]}")

    r_72h = obs_window_sum(obs_times, obs_series["Ratnapura"], TARGET_BOUNDARIES[0])
    print(f"  Ratnapura 72h total ending {TARGET_BOUNDARIES[0]}: {r_72h:.1f} mm")

    print("\nLoading Nov 1 initialization forecast increments (Ratnapura, Kegalle)...")
    valid_times, increments = load_forecast_increments(INIT_DATES[0], districts=["Ratnapura", "Kegalle"])
    print(f"  valid times: {valid_times[0]} .. {valid_times[-1]} ({len(valid_times)} steps)")
    print(f"  increments['Ratnapura'] shape: {increments['Ratnapura'].shape}")
    total_15d_ctrl = increments["Ratnapura"][0].sum()
    total_15d_mean = increments["Ratnapura"].mean(axis=0).sum()
    print(f"  Ratnapura 15-day forecast total (control member): {total_15d_ctrl:.1f} mm")
    print(f"  Ratnapura 15-day forecast total (ensemble mean):  {total_15d_mean:.1f} mm")

    print("\nSpot-check: forecast 72h total at lead+5 (all-forecast window) vs lead+1 (obs-fill needed)")
    t5 = INIT_DATES[0] + timedelta(days=5)
    r5 = forecast_72h_totals(valid_times, increments["Ratnapura"], INIT_DATES[0], t5, obs_times, obs_series["Ratnapura"])
    print(f"  target={t5}, lead=5d: ensemble-mean 72h total = {r5.mean():.1f} mm (range {r5.min():.1f}-{r5.max():.1f})")
