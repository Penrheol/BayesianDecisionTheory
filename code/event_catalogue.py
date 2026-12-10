"""
Shared event catalogue for the nine-TC re-download effort, starting with
the three most recent events. Landfall/closest-approach dates verified
via web search against Wikipedia and disaster-response sitreps (see
chat record); cross-checked against the Ditwah paper's own Table 7
month/year statements -- all consistent to within the Oct31/Nov1
boundary case (NILAM).

Window convention: the FULL CALENDAR MONTH containing landfall, matching
the convention already used for the real Ditwah (Nov 2025) case in
ditwah_data_ingestion.py -- not a custom +/-N-day window per event, so
the same downstream ingestion code (deaccumulation, 72h windowing,
district averaging) can be reused with minimal change.

Domain: identical box already used and verified for Ditwah (0.1 deg IFS
ENS coverage), so the same district_grid_mapping.py masks apply
unchanged: lat 5.0N-12.0N, lon 78.0E-83.0E.
"""
from dataclasses import dataclass
from datetime import date


DOMAIN = {"north": 12.0, "south": 5.0, "west": 78.0, "east": 83.0}


@dataclass
class TCEvent:
    name: str
    landfall_or_closest_approach: date
    year: int
    month: int          # calendar month to download in full
    note: str


# All nine events from the Ditwah paper's Table 7 (Section 10.2), with
# verified specific dates (paper only states month/year). Ordered most-
# to least-recent. The three most recent are flagged for the initial
# re-download pass.
EVENTS = [
    TCEvent("MANDOUS", date(2022, 12, 9), 2022, 12,
            "Landfall near Mamallapuram, Tamil Nadu, Dec 9 2022 (also affected coastal SL)."),
    TCEvent("BUREVI", date(2020, 12, 2), 2020, 12,
            "Direct Sri Lanka landfall, Trincomalee district, evening of Dec 2 2020."),
    TCEvent("GAJA", date(2018, 11, 16), 2018, 11,
            "Landfall Tamil Nadu Nov 16 2018; correct non-detection case in the paper (sub-Amber rainfall in SL)."),
    TCEvent("OCKHI", date(2017, 11, 30), 2017, 11,
            "Depression formed off SE Sri Lanka ~Nov 29-30 2017; no clean single landfall date "
            "(re-curved to Kerala Dec 1, Lakshadweep Dec 2, dissipated near Gujarat Dec 6)."),
    TCEvent("VARDAH", date(2016, 12, 12), 2016, 12,
            "Landfall near Chennai, Dec 12 2016; no direct Sri Lanka landfall."),
    TCEvent("ROANU", date(2016, 5, 21), 2016, 5,
            "Bangladesh landfall May 21 2016; no direct Sri Lanka landfall but 105 SL deaths reported."),
    TCEvent("MADI", date(2013, 12, 12), 2013, 12,
            "Landfall Tamil Nadu (Vedaranyam) Dec 12 2013; no direct Sri Lanka landfall."),
    TCEvent("NILAM", date(2012, 10, 31), 2012, 10,
            "Landfall near Chennai Oct 31 2012 (paper rounds to 'Nov 2012' -- boundary case, "
            "verify which calendar month to actually download)."),
    TCEvent("THANE", date(2011, 12, 30), 2011, 12,
            "Landfall Tamil Nadu/Puducherry Dec 30 2011; no direct Sri Lanka landfall."),
]

MOST_RECENT_THREE = EVENTS[:3]  # MANDOUS, BUREVI, GAJA


def month_date_range(event: TCEvent):
    """Return (first_day, n_days) for the full calendar month to download."""
    import calendar
    n_days = calendar.monthrange(event.year, event.month)[1]
    return date(event.year, event.month, 1), n_days


if __name__ == "__main__":
    for e in MOST_RECENT_THREE:
        first, n = month_date_range(e)
        print(f"{e.name:<10} landfall~{e.landfall_or_closest_approach}  "
              f"download month {first.strftime('%Y-%m')} ({n} days)  -- {e.note}")
