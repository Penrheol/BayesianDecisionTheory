"""
Real-data ingestion for ERA5-Land hourly total precipitation
(Data/era5land_9events/), used as ground truth for MANDOUS/BUREVI/GAJA
(no blend60-equivalent exists for those) and as a cross-check against
real blend60 observations for Ditwah (Nov 2025), before trusting it for
the events where no independent check is possible.

Two real, verified-against-the-actual-files quirks handled here:

1. CDS-Beta wraps the netcdf output in a zip archive (confirmed via
   `file` on the downloaded .nc -- it's actually a zip containing
   data_0.nc). `_ensure_extracted` unzips once, idempotently.

2. ERA5-Land's hourly total_precipitation is accumulated from 00:00 UTC
   each day and resets at 01:00 -- but the value AT 00:00 on day D is
   actually the final accumulated total for day D-1, not day D (a
   well-documented ECMWF labelling quirk: the accumulation that started
   at D-1 01:00 finishes and is stamped D 00:00). Verified directly
   against the downloaded data: the value at 2022-12-01 00:00 is the
   largest in its run, then drops to ~0 at 2022-12-01 01:00 and climbs
   again through the day. This means:
     - the raw value at every day's 00:00 timestamp belongs to the
       PREVIOUS day and is discarded here (it's the previous day's last
       hour, which we can't otherwise reconstruct without one extra hour
       of data before our download window -- a documented, minor edge
       gap, not silently ignored)
     - hourly increments for day D are: incr(D, 01:00) = tp(D,01:00) - 0,
       incr(D, h) = tp(D,h) - tp(D,h-1) for h=2..23
     - day D's OWN final hour (D 23:00 -> D+1 00:00) needs the value at
       D+1's 00:00 timestamp, which for the LAST day of a downloaded
       month is one hour beyond our request -- so the final hour of the
       last day of each event-month is not computable and is left out
       (documented, affects at most the very last hour of the series).
"""
import os
import zipfile
from datetime import datetime, timezone

import netCDF4 as nc
import numpy as np

from district_grid_mapping import build_grid_masks, district_average, BLEND60_DISTRICTS

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _ensure_extracted(zip_or_nc_path):
    """CDS-Beta wraps netcdf downloads in a zip. Detect and extract once,
    idempotently, returning the path to the real netCDF file inside."""
    with open(zip_or_nc_path, "rb") as f:
        magic = f.read(4)
    if magic[:2] != b"PK":  # not a zip -- already a real netCDF file
        return zip_or_nc_path

    extract_dir = zip_or_nc_path + "_extracted"
    inner_path = os.path.join(extract_dir, "data_0.nc")
    if not os.path.exists(inner_path):
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_or_nc_path) as zf:
            names = zf.namelist()
            zf.extractall(extract_dir)
        if not os.path.exists(inner_path):
            # fall back to whatever the archive actually contained
            candidates = [n for n in names if n.endswith(".nc")]
            if not candidates:
                raise ValueError(f"no .nc file found inside {zip_or_nc_path}: {names}")
            inner_path = os.path.join(extract_dir, candidates[0])
    return inner_path


def load_era5land_hourly_district_series(nc_path, districts=None):
    """Load one event-month's ERA5-Land file, deaccumulate correctly (see
    module docstring), and return district-average hourly rainfall (mm).

    Returns:
        times: list of datetimes, hour-ending timestamps, covering
            <month> day 1 at 01:00 through the second-to-last hour of the
            last day (see docstring re: the final-hour edge gap).
        series: dict {district: np.ndarray of same length as times}, mm.
    """
    if districts is None:
        districts = BLEND60_DISTRICTS

    real_path = _ensure_extracted(nc_path)
    ds = nc.Dataset(real_path)
    try:
        vt = ds.variables["valid_time"][:]
        # Naive UTC datetimes throughout, matching blend60/IFS-ENS convention
        # elsewhere in this codebase (ditwah_data_ingestion.py) so the two
        # ground-truth sources are directly comparable/interchangeable.
        raw_times = [datetime.fromtimestamp(int(x), tz=timezone.utc).replace(tzinfo=None) for x in vt]
        tp = np.asarray(ds.variables["tp"][:]) * 1000.0  # m -> mm, shape (n_hours, lat, lon)
        lat = ds.variables["latitude"][:]
        lon = ds.variables["longitude"][:]
    finally:
        ds.close()

    # Verify this file's grid matches district_grid_mapping's expected
    # native 0.1 deg grid exactly (same domain/resolution as Ditwah) --
    # required for build_grid_masks()'s cached masks to be valid here.
    from district_grid_mapping import GRID_LAT, GRID_LON
    if not (np.allclose(lat, GRID_LAT, atol=1e-4) and np.allclose(lon, GRID_LON, atol=1e-4)):
        raise ValueError(
            f"ERA5-Land grid in {nc_path} doesn't match the expected 0.1 deg "
            f"domain (lat {lat.min()}-{lat.max()}, lon {lon.min()}-{lon.max()}) "
            "-- masks would silently misalign."
        )

    masks, _ = build_grid_masks(districts=districts)
    district_grid = {d: district_average(tp, masks[d]) for d in districts}  # each (n_hours,)

    # Deaccumulate per the documented day-reset convention. Key correction
    # (verified against the actual printed data sequence): the value AT
    # hour=0 is the FINAL hour of the PREVIOUS day's cycle -- it is a
    # perfectly normal consecutive diff against the previous stored value
    # (that day's 23:00), NOT a reset point. The reset happens between
    # hour=0 and hour=1: hour=1's own cumulative value already IS that
    # hour's full increment (its "previous" value, hour=0, belongs to an
    # entirely different, already-finished cycle and must NOT be
    # subtracted). Only the very first raw timestamp in the whole file is
    # discarded (orphaned -- it's the end of a cycle we have no earlier
    # data for, since our download starts exactly at that boundary).
    out_times = []
    out_series = {d: [] for d in districts}

    n = len(raw_times)
    for i in range(1, n):  # start at 1: raw_times[0] has no valid predecessor
        t = raw_times[i]
        reset_point = (t.hour == 1)
        out_times.append(t)
        for d in districts:
            if reset_point:
                incr = district_grid[d][i]
            else:
                incr = district_grid[d][i] - district_grid[d][i - 1]
            out_series[d].append(max(incr, 0.0))  # guard tiny negative float noise

    for d in districts:
        out_series[d] = np.array(out_series[d])

    return out_times, out_series


def window_sum(times, series, window_end, window_hours=72):
    """Sum of hourly values in (window_end - window_hours, window_end],
    matching ditwah_data_ingestion.obs_window_sum's semantics exactly, so
    the two ground-truth sources are interchangeable downstream."""
    from datetime import timedelta
    window_start = window_end - timedelta(hours=window_hours)
    total = 0.0
    n_found = 0
    for t, v in zip(times, series):
        if window_start < t <= window_end:
            total += v
            n_found += 1
    expected_n = window_hours
    if n_found < expected_n:
        raise ValueError(
            f"window ({window_start}, {window_end}] only found {n_found}/{expected_n} "
            "hourly values -- likely outside the available data range or spans the "
            "documented edge gaps (month start/end)."
        )
    return total


if __name__ == "__main__":
    # Cross-check: ERA5-Land vs real blend60 for Ditwah (Nov 2025).
    from ditwah_data_ingestion import (
        load_blend60_hourly_series, obs_window_sum, TARGET_BOUNDARIES,
    )

    era5_path = os.path.join(_THIS_DIR, "Data", "era5land_9events", "era5land_ditwah_202511.nc")
    districts = ["Ratnapura", "Kegalle", "Colombo", "Anuradhapura"]

    print("Loading ERA5-Land Ditwah series...")
    era5_times, era5_series = load_era5land_hourly_district_series(era5_path, districts=districts)
    print(f"  {len(era5_times)} hourly values, {era5_times[0]} .. {era5_times[-1]}")

    print("Loading real blend60 series (already verified)...")
    blend_times, blend_series = load_blend60_hourly_series(districts=districts)

    print(f"\n{'target':<20}{'district':<14}{'blend60_72h':>14}{'era5land_72h':>14}{'ratio':>8}")
    for T in TARGET_BOUNDARIES:
        for d in districts:
            b = obs_window_sum(blend_times, blend_series[d], T)
            try:
                e = window_sum(era5_times, era5_series[d], T)
            except ValueError:
                e = float("nan")
            ratio = e / b if b > 0 else float("nan")
            print(f"{str(T):<20}{d:<14}{b:>14.1f}{e:>14.1f}{ratio:>8.2f}")
