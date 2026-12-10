"""
Download ERA5-Land hourly total precipitation (0.1 deg native resolution)
for October 2025 -- the antecedent month before TC Ditwah's Sri Lanka
landfall (27-28 November 2025).

This extends the existing era5land_9events/era5land_ditwah_202511.nc
(November 2025, already downloaded) backward by one month, so the
Antecedent Precipitation Index (API, Section 4.5 of the paper) can be
built up from real data covering the start of the relevant rainy season
rather than only from 1 November onward.

Reuses the same domain, dataset, and deaccumulation convention as
download_era5land_events.py (see that file's docstring for the
deaccumulation gotcha -- ERA5-Land hourly total_precipitation resets to
zero at 00:00 UTC each day, so 24 hourly values must be deaccumulated
per calendar day, not treated as one continuous accumulation).

Requires a CDS API personal access token in ~/.cdsapirc:
    url: https://cds.climate.copernicus.eu/api
    key: <your CDS personal access token>

Run directly from terminal:
    python3 download_era5land_october2025.py
"""
import os
import calendar

import cdsapi

DOMAIN = {"north": 12.0, "south": 5.0, "west": 78.0, "east": 83.0}
OUTPUT_DIR = "Data/era5land_9events"
DATASET = "reanalysis-era5-land"

ALL_HOURS = [f"{h:02d}:00" for h in range(24)]


def download_month(client, label, year, month, output_dir=OUTPUT_DIR):
    n_days = calendar.monthrange(year, month)[1]
    os.makedirs(output_dir, exist_ok=True)
    target = os.path.join(output_dir, f"era5land_{label.lower()}_{year}{month:02d}.nc")

    request = {
        "variable": ["total_precipitation"],
        "year": str(year),
        "month": f"{month:02d}",
        "day": [f"{d:02d}" for d in range(1, n_days + 1)],
        "time": ALL_HOURS,
        "area": [DOMAIN["north"], DOMAIN["west"], DOMAIN["south"], DOMAIN["east"]],  # N/W/S/E
        "format": "netcdf",  # verify: may need to be 'data_format' on current CDS API
    }
    print(f"Requesting ERA5-Land {label} {year}-{month:02d} ({n_days} days x 24h) -> {target}")
    client.retrieve(DATASET, request, target)
    print(f"  done: {target}")


if __name__ == "__main__":
    client = cdsapi.Client()

    # October 2025: antecedent month immediately preceding Ditwah's landfall.
    print("\n=== Ditwah antecedent month (Oct 2025) ===")
    download_month(client, "Ditwah_Oct", 2025, 10)
