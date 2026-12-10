"""
ditwah_dynamic_t3.py -- real dynamic Tier 3 threshold for Ditwah, David
2026-07-20 ("T3 should be dynamic"). Mirrors the Fiji paper's shared-
module pattern (fiji_levuka_vt.py) but sourced from DITWAH'S OWN real
data and the Ditwah paper's own settled formula (Section 4.3-4.4), not
transplanted from Fiji.

REAL FORMULA (ditwah_ews_paper_draft_v54, Section 4.3-4.4, Table 4/
Section 8 parameters for disaster-management/NBRI-style Tier 3 agencies):

  V(t) = API(t) / API_critical
  p*(t) = max( p*_base / [1 + beta * V(t) * (1 - p*_base)], p*_floor )

  p*_base = 0.10, beta = 1.5, p*_floor = 0.05 (Section 4.4: p_timely~=0.05
  exceeds the 1/N_ens~=0.02 ensemble-noise floor, so the timely-action
  constraint binds -- this project's already-settled floor correction,
  0.05 not the superseded 0.02).

  API(t) = P(t) + gamma_API * API(t-1), gamma_API = 0.85, real ERA5-Land
  Oct+Nov 2025 precipitation (compute_vt_table4.py, already validated,
  Table 4's authoritative source). API_critical = API on 17 November
  2025 (real reference date: first confirmed landslide deaths).

Table 4 in the paper profiles 5 real "most severely affected" districts
(Ratnapura, Kegalle, Kandy, Kalutara, Matale) -- this module's
get_v_series()/dynamic_t3_pstar() apply the identical real formula and
parameters to ANY district with valid ERA5-Land data (the underlying
API/V(t) computation in compute_vt_table4.py already covers all 25
districts, it's the paper's own narrative that focuses on 5). Districts
outside the profiled 5 are not independently NBRI-validated for this
specific beta, but use the same real precipitation-driven mechanism --
flagged per-use, not silently presented as equivalent to the profiled 5.
"""
from datetime import datetime

from compute_vt_table4 import build_api_series
from district_grid_mapping import BLEND60_DISTRICTS

P_BASE = 0.10
BETA = 1.5
P_FLOOR = 0.05
REF_DATE = datetime(2025, 11, 17).date()

PROFILED_DISTRICTS = ["Ratnapura", "Kegalle", "Kandy", "Kalutara", "Matale"]


def dynamic_t3_pstar(v):
    """Real formula, Section 4.3-4.4."""
    return max(P_BASE / (1 + BETA * v * (1 - P_BASE)), P_FLOOR)


_CACHE = {}


def get_v_series(district):
    """Returns {date: V(t)} for one district, real ERA5-Land API(t)/API_critical,
    API_critical = API on 17 Nov 2025. Raises if API_critical is zero/missing
    (no real antecedent-rain-driven V(t) can be computed for that district)."""
    if not _CACHE:
        all_days, API = build_api_series(BLEND60_DISTRICTS)
        _CACHE["all_days"] = all_days
        _CACHE["API"] = API
    all_days, API = _CACHE["all_days"], _CACHE["API"]
    api_critical = API[district].get(REF_DATE)
    if not api_critical:
        raise ValueError(f"{district}: real API_critical (17 Nov 2025) is zero/missing -- "
                          f"no real dynamic V(t) can be computed for this district")
    return {d: API[district][d] / api_critical for d in all_days}, api_critical


if __name__ == "__main__":
    print(f"Real dynamic T3 formula check: p*_base={P_BASE}, beta={BETA}, floor={P_FLOOR}")
    print(f"Floor reached when V(t) >= {(P_BASE/P_FLOOR - 1)/(BETA*(1-P_BASE)):.2f} (paper's own value: 0.74)\n")
    for d in sorted(BLEND60_DISTRICTS):
        try:
            v_series, api_crit = get_v_series(d)
            v_landfall = v_series[datetime(2025, 11, 27).date()]
            p_landfall = dynamic_t3_pstar(v_landfall)
            flag = "" if d in PROFILED_DISTRICTS else "  (not one of Table 4's 5 profiled districts)"
            print(f"  {d:<15} API_critical={api_crit:7.1f}  V(27 Nov)={v_landfall:5.2f}  "
                  f"p*(27 Nov)={p_landfall:.3f}{flag}")
        except ValueError as e:
            print(f"  {d:<15} {e}")
