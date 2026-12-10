"""
cl_sensitivity_sweep_multievent_v4.py -- David, 2026-11-24: build our own
paper's cost-loss framework into the analysis. v4 = v3 plus (1) a
--category option (Red = 150 mm/72h as before; Amber = 100 mm/72h, the
category the paper's Tier 1 and Tier 2 use), and (2) the swept value
relabelled as p*, the paper's threshold p* = c/(c+l) (Rogers et al. 2026,
Eq. 2.2), which equals Richardson's (2000) C/L. The paper's cost ratio is
l/c = (1-p*)/p*; e.g. p* = 0.10 <-> l/c = 9 (disaster management).
Action rule: act if P >= k*p*.

v3 notes follow.
cl_sensitivity_sweep_multievent_v3.py -- David, 2026-11-23: "both are okay
to include" (NILAM as Oct 2012, ROANU May 2016). v3 = v2 plus any of the six
further Table 7 events (OCKHI, VARDAH, ROANU, MADI, NILAM, THANE) whose
TIGGE cf/pf and ERA5-Land files exist in Data/. The new events are built
with the existing four_event_cal_vs_ens.build_historical_event_records and
cached separately (sweep_extra_events_cache.pkl); HISTORICAL_EVENTS and the
Ditwah paper's event_data_cache.pkl are NOT changed. With no new files the
results equal v2. Note: with more events, Ditwah's leave-one-out calibration
trains on more events than in the TC Ditwah paper, so its numbers can differ
from the paper's.

Original v2 notes follow.
cl_sensitivity_sweep_multievent.py -- David, 2026-11-23: "multiple events
would be good". Extends ditwah_cl_sensitivity_sweep.py (v1, Ditwah only)
to every event held locally: Ditwah (Nov 2025) + Mandous (Dec 2022),
Burevi (Dec 2020), Gaja (Nov 2018).

SENSITIVITY ANALYSIS ONLY: the C/L grid is assumed, not anyone's costs.
No synthetic data.

Calibration is leave-one-event-out: each event's probabilities come from
the same v2 recipe (tapered smoothing w_max=7, isotonic CAL per cumulative
threshold, monotone projection) fitted on the OTHER events only. For
Ditwah this is identical to v1 (trained on the three historical events).

Observations: Ditwah = blend60 (CML+NBRI); historical events =
bias-corrected ERA5-Land (four_event_cal_vs_ens.py), a stated assumption
of the existing pipeline, not gauge truth.

Dynamic Tier 3 is NOT evaluated here: its V(t) needs an API_critical
reference that exists only for Ditwah (17 Nov 2025).

Rules: act if P_Red >= k * a, k = 1 (textbook), 1.5, 2, 3. Metric:
Richardson (2000) V via cal_ens_verification.relative_value.
"""
import csv, os
import numpy as np
from four_category_calibration import CUM_THRESHOLDS, HISTORICAL_EVENTS
from four_event_cal_vs_ens import isotonic_cal_fit_predict
from cal_smoothed_sweep import get_event_data
from cal_smoothed import add_tapered_smoothed_fraction
from sklearn.isotonic import isotonic_regression
from cal_ens_verification import relative_value
from ditwah_cal_trajectory_v2 import W_MAX, LEAD_MAX
from ditwah_dynamic_t3 import PROFILED_DISTRICTS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "Bayes 5 - Kalu Ganga Flood and Landslide", "Analysis")
ALPHAS = [0.04, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
KS = [1.0, 1.5, 2.0, 3.0]
LEAD_BANDS = [(1, 15), (1, 3), (4, 7), (8, 15)]
import glob, pickle
from four_event_cal_vs_ens import build_historical_event_records
EXTRA = ["ockhi", "vardah", "roanu", "madi", "nilam", "thane"]
_HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA_CACHE = os.path.join(_HERE, "sweep_extra_events_cache.pkl")


def available_extra():
    ok = []
    for e in EXTRA:
        t = [os.path.join(_HERE, "Data", "tigge_9events", f"tigge_{e}_{k}.nc") for k in ("cf", "pf")]
        era = glob.glob(os.path.join(_HERE, "Data", "era5land_9events", f"era5land_{e}_*.nc"))
        if all(os.path.exists(x) for x in t) and era:
            ok.append(e)
    return ok


def load_events():
    ev = dict(get_event_data())
    extra = available_extra()
    cache = {}
    if os.path.exists(EXTRA_CACHE):
        with open(EXTRA_CACHE, "rb") as f:
            cache = pickle.load(f)
    for e in extra:
        if e not in cache:
            recs = build_historical_event_records(e, verbose=True)
            for r in recs:
                r["event"] = e
            cache[e] = recs
            with open(EXTRA_CACHE, "wb") as f:
                pickle.dump(cache, f)
        ev[e] = cache[e]
    return ev, ["ditwah"] + HISTORICAL_EVENTS + extra


EVENTS = None
import sys
CATEGORY = sys.argv[sys.argv.index("--category") + 1] if "--category" in sys.argv else "Red"
CAT_IDX = {"Yellow": 0, "Amber": 1, "Red": 2}[CATEGORY]


def build_records():
    global EVENTS
    ev, EVENTS = load_events()
    print("events:", EVENTS)
    for e in EVENTS:
        for name, th in CUM_THRESHOLDS.items():
            add_tapered_smoothed_fraction(ev[e], name, th, w_max=W_MAX, lead_max=LEAD_MAX)
    out = []
    for held in EVENTS:
        train = [r for e in EVENTS if e != held for r in ev[e]]
        test = ev[held]
        cal = {}
        for name, th in CUM_THRESHOLDS.items():
            cal[name] = isotonic_cal_fit_predict(
                np.array([r["smoothed_frac"][name] for r in train]),
                np.array([1 if r["observed_mm"] >= th else 0 for r in train]),
                np.array([r["smoothed_frac"][name] for r in test]))
        proj = np.array([isotonic_regression(row, increasing=False)
                         for row in np.stack([cal["Yellow"], cal["Amber"], cal["Red"]], axis=1)])
        for i, r in enumerate(test):
            out.append(dict(event=held, district=r["district"], target=r["target"], lead=r["lead"],
                            p=float(proj[i, CAT_IDX]), obs=int(r["observed_mm"] >= CUM_THRESHOLDS[CATEGORY])))
    return out


def V_at(p, o, thr, a):
    act = p >= thr
    h = np.sum(act & (o == 1)); m = np.sum(~act & (o == 1))
    f = np.sum(act & (o == 0)); c = np.sum(~act & (o == 0))
    if h + m == 0 or f + c == 0:
        return np.nan, int(act.sum())
    return relative_value(a, o.mean(), h / (h + m), f / (f + c)), int(act.sum())


def main():
    recs = build_records()
    rows = []
    groups = [(f"pooled {len(EVENTS)} events", lambda r: True)] + [(e, (lambda e: lambda r: r["event"] == e)(e)) for e in EVENTS]
    groups += [(f"pooled {len(EVENTS)} events, 5 profiled districts", lambda r: r["district"] in PROFILED_DISTRICTS)]
    for gname, gf in groups:
        for lo, hi in LEAD_BANDS:
            sel = [r for r in recs if gf(r) and lo <= r["lead"] <= hi]
            if not sel:
                continue
            p = np.array([r["p"] for r in sel]); o = np.array([r["obs"] for r in sel])
            for a in ALPHAS:
                row = dict(group=gname, leads=f"{lo}-{hi}", n=len(sel), n_events=int(o.sum()),
                           base_rate=round(float(o.mean()), 4), p_min=round(float(p.min()), 4), p_star=a, l_over_c=round((1 - a) / a, 2))
                for k in KS:
                    V, nact = V_at(p, o, min(k * a, 0.99), a)
                    row[f"V_k{k}"] = V
                    row[f"frac_act_k{k}"] = round(nact / len(sel), 4)
                rows.append(row)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"cl_sensitivity_sweep_v4_{CATEGORY.lower()}_{len(EVENTS)}events.csv")
    with open(fn, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", fn, len(rows), "rows;", len(recs), "records")


if __name__ == "__main__":
    main()
