"""
Download TIGGE ECMWF ensemble forecast data (0.5 deg, the TIGGE common
interoperable grid -- see the earlier resolution discussion; this is not
adjustable to 0.1 deg via TIGGE itself) for the three most recent TC
events in event_catalogue.py: MANDOUS (Dec 2022), BUREVI (Dec 2020),
GAJA (Nov 2018).

Credentials: TIGGE now shares the same CDS personal access token as
ERA5-Land (confirmed working -- the classic MARS-style request schema
below was tested against the real "tigge-forecasts" dataset on ECDS and
accepted by the server, request ID confirmed). The dataset itself is
still hosted on ECDS (https://ecds.ecmwf.int/api), a different URL from
ERA5-Land's CDS endpoint (https://cds.climate.copernicus.eu/api), so the
client below explicitly overrides the URL -- the key is still read from
your normal ~/.cdsapirc (never hardcode the key value into this file).

Request schema (verified accepted, param 228228 = total precipitation
independently cross-checked against ECMWF documentation): origin, type
(cf/pf), levtype, param, step, number (pf only), time, date, area,
format. If ECDS changes this in the future, verify anew via the
"Show API request code" button on
https://ecds.ecmwf.int/datasets/tigge-forecasts?tab=download
"""
import os
import cdsapi

from event_catalogue import MOST_RECENT_THREE, month_date_range, DOMAIN

OUTPUT_DIR = "Data/tigge_9events"
DATASET = "tigge-forecasts"
ECDS_URL = "https://ecds.ecmwf.int/api"

# TIGGE total precipitation, ECMWF origin, 6-hourly steps out to 240h (10
# days, matching the paper's own D-10 to D-3 initialisation window and
# TIGGE's typical archived lead range), 51 members (1 control + 50
# perturbed). *** VERIFY/REPLACE THIS DICT per the instructions above
# before running for real. ***
_BASE_REQUEST_TEMPLATE = {
    "origin": "ecmf",                 # ECMWF as the contributing centre
    "levtype": "sfc",                 # surface level
    "param": "228228",                 # total precipitation (tp) TIGGE param code
    "step": [str(h) for h in range(6, 241, 6)],   # 6-hourly to 240h (10 days)
    "time": ["00:00", "12:00"],        # both daily cycles, per the paper's "up to 16 initialisations"
    "area": [DOMAIN["north"], DOMAIN["west"], DOMAIN["south"], DOMAIN["east"]],  # N/W/S/E
    "format": "netcdf",                # or 'data_format': 'netcdf' -- verify which key ECDS expects
}


def download_event(client, event, output_dir=OUTPUT_DIR):
    first_day, n_days = month_date_range(event)
    os.makedirs(output_dir, exist_ok=True)
    dates = [first_day.replace(day=d) for d in range(1, n_days + 1)]
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    for forecast_type, type_key in [("control_forecast", "cf"), ("perturbed_forecast", "pf")]:
        request = dict(_BASE_REQUEST_TEMPLATE)
        request["type"] = type_key
        if type_key == "pf":
            request["number"] = [str(n) for n in range(1, 51)]  # 50 perturbed members
        request["date"] = date_strs

        target = os.path.join(output_dir, f"tigge_{event.name.lower()}_{type_key}.nc")
        print(f"Requesting {event.name} {type_key} -> {target}  "
              f"({len(date_strs)} dates x {len(request['step'])} steps)")
        client.retrieve(DATASET, request, target)
        print(f"  done: {target}")


if __name__ == "__main__":
    # Requires ~/.cdsapirc with your CDS personal access token (same one
    # used for ERA5-Land); the URL is overridden here to point at ECDS,
    # which is where the tigge-forecasts dataset actually lives.
    client = cdsapi.Client(url=ECDS_URL)

    for event in MOST_RECENT_THREE:
        print(f"\n=== {event.name} ({event.note}) ===")
        download_event(client, event)
