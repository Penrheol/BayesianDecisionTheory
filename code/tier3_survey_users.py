"""
tier3_survey_users.py  (2026-12-10, RSPA-2026-0776 revision; paper Table 5, Section 5.6)

Tier 3 for the surveyed users: each user applies its own threshold p* = C/L
(elicitation_survey_pstar_v2: C = cost of acting, L = total loss under
inaction, both as reported in the survey) to the calibrated probability
P(>=Red), i.e. P(>=150 mm in 72 h). Assumption, as stated in the paper: each
firm's loss refers to the Red event (>=150 mm / 72 h).

Calibrated probabilities (CAL) are those of the paper's configuration
(verification_reliability_value.build logic: isotonic, lead-tapered causal
smoothing w_max = 7, PAVA projection across categories, leave-one-event-out
over Ditwah, Mandous, Burevi, Gaja), rebuilt here with district and target
date kept so that lead times can be computed.

For each user (C/L = alpha):
  * Ditwah (held-out) records: share of records acting (CAL >= alpha), hit rate,
    false-alarm rate, false-alarm ratio and relative economic value V of CAL;
  * all four events pooled: V of CAL at alpha; V of raw ENS acting at alpha
    (own p*); V of raw ENS at its best threshold (envelope);
  * the 27 Nov 2025 landfall target, over the verified blend60 districts that
    observed >=150 mm / 72 h: number with a sustained crossing of alpha
    (CAL >= alpha at that initialisation and every later one, as in
    ditwah_cal_trajectory_v2.tier_crossing_dates) and the min / median / max
    lead in days.

V is verification_reliability_value.value (Richardson 2000), imported, not retyped.

Usage:  python tier3_survey_users.py [OUTDIR]
        (run from the folder holding the modules and event_data_cache.pkl;
         OUTDIR defaults to "Bayes Paper 1 - Ditwah/Reviews")
Writes: OUTDIR/tier3_survey_users_v2.csv
"""
import copy
import csv
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, ".")
from sklearn.isotonic import isotonic_regression  # noqa: E402

from cal_smoothed import add_tapered_smoothed_fraction  # noqa: E402
from cal_smoothed_sweep import get_event_data  # noqa: E402
from district_grid_mapping import BLEND60_DISTRICTS_VERIFIED  # noqa: E402
from elicitation_survey_pstar import RESPONSES  # noqa: E402
from four_category_calibration import CUM_THRESHOLDS, HISTORICAL_EVENTS  # noqa: E402
from four_event_cal_vs_ens import isotonic_cal_fit_predict  # noqa: E402
from verification_reliability_value import envelope, value  # noqa: E402

EVENTS = ["ditwah"] + HISTORICAL_EVENTS
RED = CUM_THRESHOLDS["Red"]
LANDFALL = datetime(2025, 11, 27)


def users():
    """Survey respondents with a quantifiable C/L, plus the revenue-share respondent."""
    out, seen = [], {}
    for r in RESPONSES:
        if r.get("cost") is None or r.get("loss") is None:
            continue
        name = f"{r['sector']} {r['role']}"
        seen[name] = seen.get(name, 0) + 1
        out.append({"user": name, "dup": seen[name], "C_over_L": r["cost"] / r["loss"],
                    "note": "upper bound" if r.get("loss_is_lower_bound") else ""})
    for u in out:  # label repeated sector/role pairs (a), (b)
        if seen[u["user"]] > 1:
            u["user"] += f" ({'ab'[u['dup'] - 1]})"
    # revenue-share agriculture respondent: cost 40 % of revenue, loss 60-100 % of revenue
    out.append({"user": "Agriculture revenue-share, L=100%", "C_over_L": 0.40 / 1.00, "note": ""})
    out.append({"user": "Agriculture revenue-share, L=60%", "C_over_L": 0.40 / 0.60, "note": ""})
    return sorted(out, key=lambda u: u["C_over_L"])


def build_rows():
    data = copy.deepcopy(get_event_data())
    for e in EVENTS:
        for name, thr in CUM_THRESHOLDS.items():
            add_tapered_smoothed_fraction(data[e], name, thr, w_max=7, lead_max=15)
    rows = []
    for held in EVENTS:
        train = [r for e in EVENTS if e != held for r in data[e]]
        test = data[held]
        cal = {}
        for name, thr in CUM_THRESHOLDS.items():
            tp = np.array([r["smoothed_frac"][name] for r in train])
            to = np.array([1 if r["observed_mm"] >= thr else 0 for r in train])
            cal[name] = isotonic_cal_fit_predict(tp, to, np.array([r["smoothed_frac"][name] for r in test]))
        proj = np.array([isotonic_regression(row, increasing=False)
                         for row in np.stack([cal["Yellow"], cal["Amber"], cal["Red"]], axis=1)])
        for i, r in enumerate(test):
            m = np.asarray(r["member_totals"])
            rows.append({"event": held, "district": r["district"], "target": r["target"],
                         "lead": r["lead"], "raw": float((m >= RED).mean()),
                         "cal": float(proj[i, 2]), "obs": int(r["observed_mm"] >= RED)})
    return rows


def sustained_lead(entries, alpha):
    """entries: [(lead, p)] for one district and target. Longest lead from which p >= alpha at every shorter lead."""
    entries = sorted(entries, key=lambda x: -x[0])  # earliest initialisation first
    for i in range(len(entries)):
        if all(p >= alpha for _, p in entries[i:]):
            return entries[i][0]
    return None


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("Bayes Paper 1 - Ditwah", "Reviews")
    rows = build_rows()
    cal = np.array([r["cal"] for r in rows])
    raw = np.array([r["raw"] for r in rows])
    obs = np.array([r["obs"] for r in rows])
    dw = np.array([r["event"] == "ditwah" for r in rows])

    landfall = [r for r in rows if r["event"] == "ditwah" and r["target"] == LANDFALL
                and r["district"] in BLEND60_DISTRICTS_VERIFIED]
    red_districts = sorted({r["district"] for r in landfall if r["obs"] == 1})
    traj = {d: [(r["lead"], r["cal"]) for r in landfall if r["district"] == d] for d in red_districts}

    out = []
    for u in users():
        a = u["C_over_L"]
        act = cal[dw] >= a
        o = obs[dw]
        h = (act & (o == 1)).sum() / max((o == 1).sum(), 1)
        f = (act & (o == 0)).sum() / max((o == 0).sum(), 1)
        far = (act & (o == 0)).sum() / max(act.sum(), 1)
        leads = [x for x in (sustained_lead(traj[d], a) for d in red_districts) if x is not None]
        out.append({
            "user": u["user"], "C_over_L": round(a, 3), "note": u["note"],
            "ditwah_month_share_acting": round(act.mean(), 2),
            "ditwah_month_hit_rate": round(h, 2),
            "ditwah_month_false_alarm_rate": round(f, 2),
            "ditwah_month_FAR": round(far, 2),
            "ditwah_month_V_CAL": round(value(cal[dw], o, a), 2),
            "pooled_V_CAL": round(value(cal, obs, a), 2),
            "pooled_V_rawENS_at_own_pstar": round(value(raw, obs, a), 2),
            "pooled_V_rawENS_best_threshold": round(envelope(raw, obs, a), 2),
            "nov27_red_districts": len(red_districts),
            "nov27_crossed": len(leads),
            "nov27_lead_min": min(leads) if leads else "",
            "nov27_lead_median": int(np.median(leads)) if leads else "",
            "nov27_lead_max": max(leads) if leads else "",
        })
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "tier3_survey_users_v2.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"Red-verified districts for the 27 Nov target ({len(red_districts)}): {', '.join(red_districts)}")
    for r in out:
        print(r)
    print("wrote", path)


if __name__ == "__main__":
    main()
