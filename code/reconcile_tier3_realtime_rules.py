"""
reconcile_tier3_realtime_rules.py -- companion to reconcile_tier3_crossings.py
(David, 2026-11-24). The paper's sustained crossing uses LATER forecasts (every
run after the crossing must stay above p*), so it is only known in hindsight.
This compares rules a decision-maker could apply in real time:
  first crossing (k=1): act at the first run with P >= p*;
  k consecutive runs (k=2, 3): act when the k most recent runs all have P >= p*.
Alert lead for a target = the longest lead at which the rule fires. Scored on
every district-target pair: hits, false alarms, POD, FAR, POFD by minimum lead.
Same data and calibration as reconcile_tier3_crossings.py. No synthetic data.
"""
import sys, csv, os
from collections import defaultdict
sys.argv = [sys.argv[0], "--category", "Red"]
import cl_sensitivity_sweep_multievent_v4 as sw
from reconcile_tier3_crossings import sustained_lead, PSTAR, OUT


def realtime_lead(entries, pstar, k):
    d = {l: p for l, p in entries}
    best = None
    for L in sorted(d, reverse=True):              # longest lead first
        window = [L + j for j in range(k)]          # current run and k-1 previous runs (longer leads)
        if all(w in d and d[w] >= pstar for w in window):
            best = L; break
    return best


def score(keys, by, obs, fn, Lmin):
    h = m = fa = cn = 0
    for key in keys:
        sl = fn(by[key]); alert = sl is not None and sl >= Lmin; o = obs[key]
        h += alert and o; fa += alert and not o; m += (not alert) and o; cn += (not alert) and not o
    return h, m, fa, cn


def main():
    recs = sw.build_records()
    by = defaultdict(list); obs = {}
    for r in recs:
        key = (r["event"], r["district"], r["target"]); by[key].append((r["lead"], r["p"])); obs[key] = r["obs"]
    rules = {"sustained (paper, hindsight)": lambda e: sustained_lead(e, PSTAR),
             "first crossing (k=1)": lambda e: realtime_lead(e, PSTAR, 1),
             "2 consecutive runs": lambda e: realtime_lead(e, PSTAR, 2),
             "3 consecutive runs": lambda e: realtime_lead(e, PSTAR, 3)}
    rows = []
    for ev in ["ditwah", "historical (mandous, burevi, gaja)", "all"]:
        keys = [k for k in by if ev == "all" or k[0] == ev or (ev.startswith("historical") and k[0] != "ditwah")]
        for name, fn in rules.items():
            for Lmin in [1, 4, 8]:
                h, m, fa, cn = score(keys, by, obs, fn, Lmin)
                rows.append(dict(events=ev, rule=name, min_lead=Lmin, hits=h, misses=m, false_alarms=fa, correct_neg=cn,
                                 POD=round(h / (h + m), 3) if h + m else None, FAR=round(fa / (h + fa), 3) if h + fa else None,
                                 POFD=round(fa / (fa + cn), 3) if fa + cn else None))
    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items()))
    with open(os.path.join(OUT, "reconcile_tier3_realtime_rules_v1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
