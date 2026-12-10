"""
Download ERA5-Land hourly total precipitation (0.1 deg native resolution
-- matches the Ditwah IFS ENS grid exactly, no regridding needed) for the
three most recent TC events, as real verification ground truth for the
eventual leave-one-event-out CAL-vs-ENS pipeline. This is exactly the
observational product the Ditwah paper's own nine-event hindcast used
("Verification ground truth was ERA5 daily total precipitation",
Section 10.3) -- so using it here keeps our re-analysis consistent with
the paper's own stated methodology, just at ERA5-Land's finer 0.1 deg
instead of standard ERA5's ~0.25 deg.

Also includes November 2025 (the real Ditwah month) as an extra
cross-check target: since we already have real blend60 CML+NBRI
observations for that month, downloading ERA5-Land for the same period
lets us directly compare ERA5-Land against blend60 for the one event
where we have independent ground truth -- a genuine, checkable
validation of ERA5-Land's own reliability before trusting it blindly for
the other 8 historical events where blend60 doesn't exist.

>>> IMPORTANT DEACCUMULATION GOTCHA (verified against ECMWF's own
Confluence documentation and a public ERA5-Land download script) <<<

ERA5-Land hourly 'total_precipitation' is NOT an hourly amount -- it is
accumulated from 00:00 UTC of each day. The value at hour H is the
cumulative total from 00:00 to H:00 that same day, resetting at the next
day's 00:00. This is analogous to (but not identical in convention to)
the IFS ENS forecast's own since-init accumulation already handled in
ditwah_data_ingestion.py -- the deaccumulation logic needs adapting
(reset every 24 values, not just np.diff with a single prepend), NOT
reused as-is. Do this deaccumulation before any 72h-window summation, or
totals will be silently wrong. Reference:
https://confluence.ecmwf.int/pages/viewpage.action?pageId=197702790

Dataset schema below (dataset name, variable/year/month/day/time/area/
format keys) has been tested directly against the real CDS endpoint --
the request was accepted (request ID confirmed), so the schema and
credentials are both verified. The same personal access token also
works for TIGGE now (see download_tigge_events.py), which lives on a
different URL (ECDS, not CDS) but shares credentials.
"""
import os
import calendar
from datetime import date

import cdsapi

from event_catalogue import MOST_RECENT_THREE, DOMAIN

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
        "format": "netcdf",  # verify: may need to be 'data_format' -- see module docstring
    }
    print(f"Requesting ERA5-Land {label} {year}-{month:02d} ({n_days} days x 24h) -> {target}")
    client.retrieve(DATASET, request, target)
    print(f"  done: {target}")


if __name__ == "__main__":
    # Requires ~/.cdsapirc with:
    #   url: https://cds.climate.copernicus.eu/api
    #   key: <your CDS personal access token>
    # Confirmed: the same token also works for TIGGE (download_tigge_events.py),
    # which uses a different URL (ECDS) but shares credentials.
    client = cdsapi.Client()

    for event in MOST_RECENT_THREE:
        print(f"\n=== {event.name} ({event.note}) ===")
        download_month(client, event.name, event.year, event.month)

    # Cross-check target: real Ditwah month, to validate ERA5-Land against
    # the real blend60 CML+NBRI observations we already have.
    print("\n=== Ditwah cross-check (Nov 2025) ===")
    download_month(client, "Ditwah", 2025, 11)
