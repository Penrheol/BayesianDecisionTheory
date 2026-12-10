"""
reconcile_tier3_crossings.py -- David, 2026-11-24: "let's reconcile the
paper's tier 3 crossings". Explains why the TC Ditwah paper reports Tier 3
crossings 14-15 days before landfall while the C/L sensitivity sweep finds
~zero value at 8-15 days for p* = 0.10 (Red).

Same calibrated P(>=Red, 150 mm/72 h) as the sweep (leave-one-event-out v2
recipe, via cl_sensitivity_sweep_multievent_v4.build_records). No synthetic
data.

Three views:
 A. Paper rule, paper targets: for each district and the landfall targets
    (27 and 28 Nov 2025), the sustained crossing = earliest init after which
    EVERY later forecast for that target has P >= p* (ditwah_cal_trajectory_v2
    .tier_crossing_dates convention). Reports the crossing lead.
 B. Paper rule, ALL targets: the same sustained rule applied to every
    district-target pair (events and non-events). A target is "alerted at
    lead L" if the sustained crossing lead >= L. Counts hits, misses, false
    alarms and POD/FAR/POFD at minimum leads 1, 4, 8, 12 days.
 C. Per-forecast rule (the sweep): fraction of forecasts at 8-15 d with
    P >= p*, split by outcome.
"""
import sys, csv, os
from collections import defaultdict
from datetime import datetime
import numpy as np
sys.argv = [sys.argv[0], "--category", "Red"]
import cl_sensitivity_sweep_multievent_v4 as sw

PSTAR = 0.10
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "Bayes 5 - Kalu Ganga Flood and Landslide", "Analysis")


def sustained_lead(entries, pstar):
    """entries: list of (lead, p) for one target. Paper convention: sort by init
    ascending (lead descending); crossing = first index from which all later
    entries are >= p*. Returns crossing lead or None."""
    e = sorted(entries, key=lambda x: -x[0])
    for i in range(len(e)):
        if all(p >= pstar for _, p in e[i:]):
            return e[i][0]
    return None


def main():
    recs = sw.build_records()
    by = defaultdict(list); obs = {}
    for r in recs:
        k = (r["event"], r["district"], r["target"])
        by[k].append((r["lead"], r["p"])); obs[k] = r["obs"]
    lines = []
    # A
    lines.append("A. Paper rule at Ditwah landfall targets (27, 28 Nov 2025), p* = 0.10, Red")
    for d in ["Ratnapura", "Kegalle", "Kandy", "Kalutara", "Matale"]:
        for t in [datetime(2025, 11, 27), datetime(2025, 11, 28)]:
            k = ("ditwah", d, t)
            if k in by:
                lines.append(f"  {d:<10} {t.date()}  crossing lead = {sustained_lead(by[k], PSTAR)} d  observed Red = {obs[k]}  max lead available = {max(l for l, _ in by[k])}")
    # B
    rows = []
    for ev in sw.EVENTS + ["all"]:
        keys = [k for k in by if ev == "all" or k[0] == ev]
        for Lmin in [1, 4, 8, 12]:
            h = m = fa = cn = 0
            for k in keys:
                sl = sustained_lead(by[k], PSTAR)
                alert = sl is not None and sl >= Lmin
                o = obs[k]
                if alert and o: h += 1
                elif alert and not o: fa += 1
                elif o: m += 1
                else: cn += 1
            pod = h / (h + m) if h + m else float("nan")
            far = fa / (h + fa) if h + fa else float("nan")
            pofd = fa / (fa + cn) if fa + cn else float("nan")
            rows.append(dict(event=ev, min_lead=Lmin, targets=len(keys), hits=h, misses=m, false_alarms=fa,
                             correct_neg=cn, POD=round(pod, 3), FAR=round(far, 3), POFD=round(pofd, 3)))
    lines.append("\nB. Paper's sustained rule applied to ALL district-target pairs, p* = 0.10, Red")
    for r in rows:
        lines.append("  " + "  ".join(f"{k}={v}" for k, v in r.items()))
    # C
    lines.append("\nC. Per-forecast rule (sweep), leads 8-15 d, p* = 0.10, Red")
    for ev in sw.EVENTS + ["all"]:
        sel = [r for r in recs if (ev == "all" or r["event"] == ev) and 8 <= r["lead"] <= 15]
        p = np.array([r["p"] for r in sel]); o = np.array([r["obs"] for r in sel])
        lines.append(f"  {ev:<8} n={len(sel)}  acts={np.mean(p >= PSTAR):.2f}  acts|event={np.mean(p[o == 1] >= PSTAR):.2f}  acts|no event={np.mean(p[o == 0] >= PSTAR):.2f}  base rate={o.mean():.2f}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "reconcile_tier3_crossings_v1.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "reconcile_tier3_crossings_v1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
