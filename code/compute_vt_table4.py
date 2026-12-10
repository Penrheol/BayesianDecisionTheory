"""
Recompute the Vulnerability Index V(t) = API(t)/API_critical for all 25
Sri Lanka districts, using REAL ERA5-Land 0.1 deg precipitation for
October + November 2025 (both now downloaded), replacing the paper's
lost/invalid original V(t) pipeline (per Section 4.5/8.1 methodology:
API(t) = P(t) + gamma_API * API(t-1), gamma_API = 0.85, API_critical =
API value on 17 November 2025, the date of first confirmed landslide
deaths, calibrated independently per district).

Note: because API(t) is linear in the daily precipitation series, any
FIXED per-district multiplicative bias cancels exactly in the ratio
V(t) = API(t)/API_critical (both numerator and denominator scale by the
same constant). So the era5land_bias_correction.py factors -- derived
only for high-rain-day (>=50mm) extremes, not validated for the
low/moderate antecedent rainfall that dominates the API build-up -- are
correctly NOT applied here; using them or not applying them would not
change V(t) at all, and applying an unvalidated correction to days it
was never checked against would be an unjustified assumption.

API is initialised at zero at 2025-09-30 (day before the October
archive begins) -- with gamma_API=0.85, the influence of this zero-start
assumption decays to 0.85^27 ~= 0.010 (1%) by 17 November and 0.85^58
~= 0.00007 by 27 November, i.e. negligible; this matches the paper's own
stated convention of initialising at "the start of the relevant rainy
season" using an exponentially-decaying index where distant history
barely matters.
"""
import os
import numpy as np
from datetime import datetime, timedelta

from district_grid_mapping import BLEND60_DISTRICTS
from era5land_data_ingestion import load_era5land_hourly_district_series, _ensure_extracted

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data", "era5land_9events")
GAMMA_API = 0.85

ALL_DISTRICTS = BLEND60_DISTRICTS  # 25 districts, already verified complete


def daily_totals(nc_path, districts):
    """Returns dict {district: {date: daily_total_mm}} from an ERA5-Land
    hourly file, real deaccumulated data (era5land_data_ingestion logic)."""
    times, series = load_era5land_hourly_district_series(nc_path, districts=districts)
    daily = {d: {} for d in districts}
    for i, t in enumerate(times):
        # hour-ending timestamp t belongs to the calendar day of (t - 1h)'s day
        # i.e. the 01:00-24:00 convention: hour 1..24(=next day 00:00) all belong
        # to the PRECEDING calendar date in this day-reset accumulation scheme.
        day = (t - timedelta(hours=1)).date()
        for d in districts:
            daily[d][day] = daily[d].get(day, 0.0) + series[d][i]
    return daily


def build_api_series(districts=ALL_DISTRICTS, gamma_api=GAMMA_API):
    """Returns (all_days, API) where API = {district: {date: API(t)}},
    using real ERA5-Land Oct+Nov 2025 data, zero-start at 2025-09-30.
    Reusable by both the Table 4 numbers and Figure 2's plot.

    gamma_api: optional override of the module default (0.85), added
    2026-07-20 so real gamma-sensitivity sweeps (paper Section 9.5,
    gamma_API in [0.80, 0.90]) can reuse this exact real pipeline instead
    of a parallel reimplementation -- see ditwah_beta_gamma_sensitivity.py."""
    oct_path = os.path.join(DATA_DIR, "era5land_ditwah_oct_202510.nc")
    nov_path = os.path.join(DATA_DIR, "era5land_ditwah_202511.nc")

    oct_daily = daily_totals(oct_path, districts)
    nov_daily = daily_totals(nov_path, districts)

    all_days = sorted(set().union(*[set(oct_daily[d]) for d in districts],
                                   *[set(nov_daily[d]) for d in districts]))

    P = {d: {} for d in districts}
    for d in districts:
        for day, v in oct_daily[d].items():
            P[d][day] = v
        for day, v in nov_daily[d].items():
            P[d][day] = v

    API = {d: {} for d in districts}
    for d in districts:
        prev = 0.0
        for day in all_days:
            p_t = P[d].get(day, 0.0)
            api_t = p_t + gamma_api * prev
            API[d][day] = api_t
            prev = api_t

    return all_days, API


def main():
    print("Loading October 2025 ERA5-Land (antecedent month)...")
    print("Loading November 2025 ERA5-Land (Ditwah month)...")
    all_days, API = build_api_series(ALL_DISTRICTS)
    print(f"Total days covered: {all_days[0]} .. {all_days[-1]} ({len(all_days)} days)")

    ref_date = datetime(2025, 11, 17).date()
    landfall_date = datetime(2025, 11, 27).date()

    print(f"\n{'District':<15}{'API(17 Nov)':>14}{'API(27 Nov)':>14}{'V(27 Nov)':>12}{'V>=1 crossing':>16}")
    results = {}
    for d in sorted(ALL_DISTRICTS):
        api_critical = API[d].get(ref_date)
        api_landfall = API[d].get(landfall_date)
        if api_critical is None or api_critical == 0:
            print(f"{d:<15}{'N/A (zero API_critical)':>60}")
            continue
        v_landfall = api_landfall / api_critical

        # V(t) >= 1 SUSTAINED crossing date: the earliest day after which
        # V(t) stays >= 1 continuously all the way through to landfall (27
        # Nov) -- consistent with the "sustained crossing" convention used
        # elsewhere in this paper for CAL tier crossings (a transient dip
        # below threshold doesn't count). Found by scanning backward from
        # landfall: the crossing date is the start of the longest unbroken
        # run of V(t)>=1 days that ends at landfall.
        crossing = None
        days_up_to_landfall = [dd for dd in all_days if dd <= landfall_date]
        v_series = {dd: API[d][dd] / api_critical for dd in days_up_to_landfall}
        if v_series[landfall_date] >= 1.0:
            crossing = landfall_date
            for dd in reversed(days_up_to_landfall):
                if v_series[dd] >= 1.0:
                    crossing = dd
                else:
                    break
        # else: never sustains a crossing through landfall (crossing stays None)

        results[d] = {"api_critical": api_critical, "v_landfall": v_landfall, "crossing": crossing}
        print(f"{d:<15}{api_critical:>14.1f}{api_landfall:>14.1f}{v_landfall:>12.2f}{str(crossing):>16}")

    v_vals = [r["v_landfall"] for r in results.values()]
    print(f"\nV(t) at landfall (27 Nov) range: {min(v_vals):.2f} ({[d for d,r in results.items() if r['v_landfall']==min(v_vals)][0]}) "
          f"to {max(v_vals):.2f} ({[d for d,r in results.items() if r['v_landfall']==max(v_vals)][0]})")

    floor_threshold = 2.96
    n_above_floor = sum(1 for v in v_vals if v >= floor_threshold)
    print(f"Districts with V(t) >= {floor_threshold} (floor) at landfall: {n_above_floor}/{len(v_vals)}")

    return results


if __name__ == "__main__":
    main()
