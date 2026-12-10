"""
Maps Sri Lanka's 25 districts (as named in the blend60 observational
product) to grid cells on the 0.1-degree ECMWF IFS ENS forecast grid
(november_2025/*.nc: lat 5.0-12.0N, lon 78.0-83.0E, 71 x 51 points).

District boundaries: geoBoundaries open dataset, LKA ADM2 (25 units,
2017 vintage, OpenStreetMap-derived), fetched from:
https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/LKA/ADM2/geoBoundaries-LKA-ADM2_simplified.geojson
Saved locally as lka_districts_geoboundaries.geojson for provenance.

Method: a grid cell is assigned to a district if the cell's center point
falls inside that district's polygon (standard "cell-center-in-polygon"
areal approximation at 0.1 deg / ~11 km resolution). Verified: every one
of the 25 districts, including the smallest (Colombo, ~699 sq km),
contains at least 6 grid cell centers -- no district needs a
nearest-point fallback.

District name spelling matches blend60's `catchment_name` list exactly
once " District" is stripped from the geoBoundaries `shapeName` field --
verified by direct set comparison (see build_masks.__main__ block).
"""
import json
import os
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
GEOJSON_PATH = os.path.join(_THIS_DIR, "lka_districts_geoboundaries.geojson")

# The IFS ENS grid actually used in november_2025/*.nc files (verified by
# direct inspection of tp_2025-11-01_cf.nc: latitude 5.0..12.0 step -0.1,
# longitude 78.0..83.0 step +0.1).
GRID_LAT = np.round(np.arange(12.0, 5.0 - 1e-9, -0.1), 6)   # descending, len 71
GRID_LON = np.round(np.arange(78.0, 83.0 + 1e-9, 0.1), 6)   # ascending, len 51

# Canonical district order, exactly as it appears in blend60's
# catchment_name variable (already alphabetical; also verified to match
# the geoBoundaries shapeName list one-to-one).
BLEND60_DISTRICTS = [
    'Ampara', 'Anuradhapura', 'Badulla', 'Batticaloa', 'Colombo', 'Galle',
    'Gampaha', 'Hambantota', 'Jaffna', 'Kalutara', 'Kandy', 'Kegalle',
    'Kilinochchi', 'Kurunegala', 'Mannar', 'Matale', 'Matara', 'Monaragala',
    'Mullaitivu', 'Nuwara Eliya', 'Polonnaruwa', 'Puttalam', 'Ratnapura',
    'Trincomalee', 'Vavuniya',
]

# Confirmed 2026-07-16 (David): these 6 northern/north-western districts
# show exactly 0.0mm of rain in EVERY hour of the real blend60
# November 2025 NetCDF files (720/720 hours, verified by direct inspection
# of District_blend60_*.nc, not just the ingestion pipeline output) -- a
# blend60 station/telecom-coverage gap, not real dry weather. Evidence
# against a genuine climatological explanation: November is the onset of
# Sri Lanka's Northeast Monsoon, which brings MORE rain to the north/east,
# not less; and a literal, unbroken exact-zero across 720 hours in 6
# separate catchments during a month containing a major landfalling TC is
# not a plausible real-weather signature. A previous session had already
# flagged this pattern as ambiguous ("dry season or coverage gap, can't
# tell") for the per-district P95 comparison in
# ditwah_interim_verification_results.md; this confirms it as a coverage
# gap and extends the finding to the pooled leave-one-event-out CAL
# verification (four_event_cal_vs_ens.py), where these districts had been
# silently included, contributing 24% of the pooled sample and materially
# inflating the reported FAR (see four_event_cal_vs_ens_results.md).
#
# Use BLEND60_DISTRICTS_VERIFIED (below) instead of BLEND60_DISTRICTS for
# any analysis that treats blend60 ground truth as real -- i.e. any
# verification, calibration-fitting, or Brier/POD/FAR computation against
# Ditwah's own observed rainfall. Forecast-only uses (e.g. the raw ENS
# grid, or CAL predictions that only need a raw ensemble fraction as
# input) are unaffected and may still use the full BLEND60_DISTRICTS list.
BLEND60_COVERAGE_GAP_DISTRICTS = [
    'Jaffna', 'Kilinochchi', 'Mannar', 'Mullaitivu', 'Puttalam', 'Vavuniya',
]

BLEND60_DISTRICTS_VERIFIED = [
    d for d in BLEND60_DISTRICTS if d not in BLEND60_COVERAGE_GAP_DISTRICTS
]


def load_district_polygons(geojson_path=None):
    """Returns {district_name (no ' District' suffix): shapely geometry}."""
    from shapely.geometry import shape
    if geojson_path is None:
        geojson_path = GEOJSON_PATH
    with open(geojson_path) as f:
        d = json.load(f)
    polys = {}
    for feat in d["features"]:
        name = feat["properties"]["shapeName"].replace(" District", "")
        polys[name] = shape(feat["geometry"])
    return polys


def build_grid_masks_for_grid(lat_arr, lon_arr, geojson_path=None, districts=None):
    """Generic version of build_grid_masks for an arbitrary lat/lon grid
    (used to rebuild district masks at coarser resolutions, e.g. 0.25 or
    0.5 deg, for the resolution-sensitivity analysis)."""
    from shapely.geometry import Point

    if districts is None:
        districts = BLEND60_DISTRICTS
    polys = load_district_polygons(geojson_path)

    missing = set(districts) - set(polys.keys())
    if missing:
        raise ValueError(f"Districts not found in geojson: {missing}")

    n_lat, n_lon = len(lat_arr), len(lon_arr)
    masks = {}
    cell_counts = {}
    for name in districts:
        poly = polys[name]
        mask = np.zeros((n_lat, n_lon), dtype=bool)
        for i, la in enumerate(lat_arr):
            for j, lo in enumerate(lon_arr):
                if poly.contains(Point(lo, la)):
                    mask[i, j] = True
        masks[name] = mask
        cell_counts[name] = int(mask.sum())
    return masks, cell_counts


def build_grid_masks(geojson_path=None, districts=None):
    """For each district, return a boolean mask of shape (n_lat, n_lon)
    marking which IFS ENS grid cells' centers fall inside that district's
    polygon.

    Returns:
        masks: dict {district_name: bool array of shape (71, 51)}
        cell_counts: dict {district_name: int}
    """
    return build_grid_masks_for_grid(GRID_LAT, GRID_LON, geojson_path=geojson_path, districts=districts)


def district_average(field, mask):
    """field: array of shape (..., n_lat, n_lon). mask: bool (n_lat, n_lon).
    Returns the spatial mean over masked cells, shape (...).

    Uses nanmean: ERA5-Land is a land-only product and masks ocean/inland-
    water grid cells as NaN (confirmed directly -- e.g. a lagoon-adjacent
    cell inside Ampara district). A plain mean would silently propagate
    NaN across the whole district average whenever any single masked cell
    fell on water; nanmean instead averages over the remaining valid land
    cells, which is the correct fix and a no-op for NaN-free fields (IFS
    ENS, TIGGE) where every masked cell has real data."""
    if mask.sum() == 0:
        raise ValueError("empty district mask -- no grid cells assigned")
    with np.errstate(invalid="ignore"):
        vals = field[..., mask]
        if np.all(np.isnan(vals)):
            raise ValueError("every grid cell in this district's mask is NaN "
                              "(district may be entirely water/lagoon at this resolution)")
        return np.nanmean(vals, axis=-1)


if __name__ == "__main__":
    polys = load_district_polygons()
    geo_names = set(polys.keys())
    blend_names = set(BLEND60_DISTRICTS)
    assert geo_names == blend_names, (
        f"Mismatch between geoBoundaries and blend60 district names: "
        f"only in geoBoundaries={geo_names - blend_names}, "
        f"only in blend60={blend_names - geo_names}"
    )
    print("District name check passed: 25/25 match exactly.")

    masks, counts = build_grid_masks()
    for name in BLEND60_DISTRICTS:
        print(f"  {name:<15}{counts[name]:>4} grid cells")
    assert all(c > 0 for c in counts.values()), "some district has zero grid cells"
    print("\nAll districts have >=1 grid cell. OK.")
