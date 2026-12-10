"""
Real-data ingestion for the TIGGE ensemble forecast files
(Data/tigge_9events/) covering MANDOUS (Dec 2022), BUREVI (Dec 2020),
and GAJA (Nov 2018) -- the three most recent historical TC events.

Verified directly against the downloaded files (not assumed):
  - Grid: native N640 reduced Gaussian, an IRREGULAR scattered point set
    (1591 points in our domain), NOT a regular lat/lon grid like the
    Ditwah IFS ENS files -- district assignment here uses direct
    point-in-polygon on the scattered (lat, lon) pairs, not the grid-cell
    masks used elsewhere.
  - tp units: kg/m^2, i.e. already mm (no *1000 conversion needed --
    different from the Ditwah IFS ENS files, which were in metres).
  - tp is cumulative since forecast init (verified monotonic
    non-decreasing across the 40 steps), 6-hourly steps from +6h to
    +240h (10 days).
  - cf file: tp shape (time, step, values); pf file: tp shape
    (number, time, step, values), 50 members. Combined here into a
    51-member ensemble (member 0 = control).

Ground truth for these events is ERA5-Land (era5land_data_ingestion.py),
bias-corrected per era5land_bias_correction.py -- there is no blend60-
equivalent for these events, so the pre-forecast (short-lead) portion of
each 72h window is filled with bias-corrected ERA5-Land rather than a
second real-time product.
"""
import os
from datetime import datetime, timedelta

import netCDF4 as nc
import numpy as np

from district_grid_mapping import BLEND60_DISTRICTS, load_district_polygons
from era5land_bias_correction import apply_correction

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TIGGE_DIR = os.path.join(_THIS_DIR, "Data", "tigge_9events")


def build_point_district_index(lat, lon, districts=None, geojson_path=None):
    """Point-in-polygon assignment for a scattered (lat, lon) point set
    (TIGGE's native reduced-Gaussian grid), analogous to
    district_grid_mapping.build_grid_masks_for_grid but for points
    instead of a regular grid.

    Returns:
        masks: dict {district: bool array of shape (n_points,)}
        counts: dict {district: int}
    """
    from shapely.geometry import Point
    if districts is None:
        districts = BLEND60_DISTRICTS
    polys = load_district_polygons(geojson_path)

    n = len(lat)
    masks = {}
    counts = {}
    for name in districts:
        poly = polys[name]
        mask = np.zeros(n, dtype=bool)
        for i in range(n):
            if poly.contains(Point(lon[i], lat[i])):
                mask[i] = True
        masks[name] = mask
        counts[name] = int(mask.sum())
    return masks, counts


def load_tigge_event(event_name, districts=None):
    """Load one event's cf+pf files, deaccumulate, and area-average onto
    districts using point-in-polygon on the native scattered grid.

    Returns:
        init_dates: list of datetimes (forecast_reference_time), one per
            initialization (62 for a full month at 00+12 UTC cycles)
        increments: dict {district: array shape (n_init, 51, 40)} -- mm
            per 6-hourly step, per ensemble member, per initialization.
        step_hours: array of the 40 forecast lead times in hours (6..240)
    """
    if districts is None:
        districts = BLEND60_DISTRICTS

    cf_path = os.path.join(TIGGE_DIR, f"tigge_{event_name.lower()}_cf.nc")
    pf_path = os.path.join(TIGGE_DIR, f"tigge_{event_name.lower()}_pf.nc")

    ds_cf = nc.Dataset(cf_path)
    ds_pf = nc.Dataset(pf_path)
    try:
        lat = np.asarray(ds_cf.variables["latitude"][:])
        lon = np.asarray(ds_cf.variables["longitude"][:])
        step_hours = np.asarray(ds_cf.variables["step"][:])  # (40,)
        time_raw = np.asarray(ds_cf.variables["time"][:])    # (n_init,) seconds since 1970
        init_dates = [datetime(1970, 1, 1) + timedelta(seconds=int(t)) for t in time_raw]

        tp_cf = np.asarray(ds_cf.variables["tp"][:])   # (n_init, 40, 1591) kg/m^2 = mm
        tp_pf = np.asarray(ds_pf.variables["tp"][:])   # (50, n_init, 40, 1591)

        masks, counts = build_point_district_index(lat, lon, districts=districts)
        zero = [d for d in districts if counts[d] == 0]
        if zero:
            print(f"  [{event_name}] WARNING: districts with 0 TIGGE points assigned: {zero}")

        increments = {}
        for d in districts:
            mask = masks[d]
            if mask.sum() == 0:
                continue
            # District-average cumulative tp, then deaccumulate over step axis.
            cf_d = np.nanmean(tp_cf[:, :, mask], axis=-1)          # (n_init, 40)
            pf_d = np.nanmean(tp_pf[:, :, :, mask], axis=-1)       # (50, n_init, 40)

            inc_cf = np.diff(cf_d, axis=-1, prepend=np.zeros((cf_d.shape[0], 1)))   # (n_init, 40)
            inc_pf = np.diff(pf_d, axis=-1, prepend=np.zeros((pf_d.shape[0], pf_d.shape[1], 1)))  # (50, n_init, 40)

            members = np.concatenate([inc_cf[:, None, :], np.moveaxis(inc_pf, 0, 1)], axis=1)  # (n_init, 51, 40)
            increments[d] = members
    finally:
        ds_cf.close()
        ds_pf.close()

    return init_dates, increments, step_hours


if __name__ == "__main__":
    for event in ["mandous", "burevi", "gaja"]:
        print(f"=== {event.upper()} ===")
        init_dates, increments, step_hours = load_tigge_event(event, districts=["Ratnapura", "Kegalle", "Colombo"])
        print(f"  {len(init_dates)} initializations, {init_dates[0]} .. {init_dates[-1]}")
        print(f"  step range: {step_hours.min()}h .. {step_hours.max()}h ({len(step_hours)} steps)")
        for d in ["Ratnapura", "Kegalle", "Colombo"]:
            arr = increments[d]
            print(f"  {d}: shape {arr.shape}, total rainfall control-member first init: {arr[0,0,:].sum():.1f} mm, "
                  f"ensemble-mean: {arr[0].mean(axis=0).sum():.1f} mm")
