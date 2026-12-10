"""
tier3_value_check_v2.py  (2026-12-03; v2 adds a beta sweep, 1.0-2.0; first version 2026-12-02, RSPA-2026-0776 revision, comment 1 / task 8)

Does the dynamic Tier 3 threshold improve decisions over the static one?
Whole-month test on every Ditwah forecast the archive supports (19 districts,
28 target windows 4 Nov - 1 Dec 2025, leads 1-15 days), not just the
landfall target.

Rules compared (CAL P(>=Red), 150 mm in 72 h):
  static          act if P >= 0.10
  dynamic         act if P >= p*(t) = max(0.10 / [1 + 1.5 V(t) 0.9], 0.05)
  dynamic, gated  as dynamic, and at least one raw member >= 150 mm
  static, gated   as static, and at least one raw member >= 150 mm

Scores, by lead band:
  hits, false alarms, misses, POD, FAR;
  total expense under the paper's own state-dependent loss: acting costs c = 1;
  a miss costs l(t) = l_base (1 + 1.5 V(t)) with l_base = 9 (p*_base = 0.10);
  reported relative to "never act" and "always act" (the better of the two)
  and to a perfect forecast:  value = (E_ref - E_rule) / (E_ref - E_perfect).
  This is the test most favourable to the dynamic rule, because the loss is the
  one the dynamic rule is optimal for when probabilities are calibrated.
  A second expense uses a constant loss l = 9 (no state dependence).

V(t) is taken on the initialisation date (what a forecaster would know).
"""
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from cal_smoothed_sweep import get_event_data  # noqa: E402
from ditwah_cal_trajectory_v2 import build_ditwah_cal_surface_v2  # noqa: E402
from ditwah_dynamic_t3 import P_BASE, P_FLOOR, get_v_series  # noqa: E402
BETAS = [1.0, 1.25, 1.5, 1.75, 2.0]


def pdyn(v, beta):
    return max(P_BASE / (1 + beta * v * (1 - P_BASE)), P_FLOOR)

RED_MM = 150.0
C, L_BASE = 1.0, 9.0
BANDS = {"1-3": (1, 3), "4-7": (4, 7), "8-15": (8, 15), "all": (1, 15)}


def main():
    surf = build_ditwah_cal_surface_v2(verbose=False)
    ev = get_event_data()["ditwah"]
    rec = {(r["district"], r["target"], r["lead"]): r for r in ev}
    rows = []
    for d, sd in surf.items():
        v_series, _ = get_v_series(d)
        for (init, tgt), val in sd.items():
            r = rec.get((d, tgt, val["lead"]))
            v = v_series.get(init.date())
            if r is None or v is None or r["observed_mm"] is None:
                continue
            m = int((np.asarray(r["member_totals"]) >= RED_MM).sum())
            rows.append({"d": d, "lead": val["lead"], "P": val["P_Red"], "V": v, "m": m,
                         "obs": r["observed_mm"] >= RED_MM})
    print(f"{len(rows)} forecasts; base rate of >= 150 mm: {np.mean([x['obs'] for x in rows]):.3f}\n")

    for beta in BETAS:
        print(f"######## beta = {beta}")
        rules = {
            "static": lambda x: x["P"] >= P_BASE,
            "dynamic": lambda x, b=beta: x["P"] >= pdyn(x["V"], b),
        }
        for band, (lo, hi) in BANDS.items():
            sub = [x for x in rows if lo <= x["lead"] <= hi]
            obs = np.array([x["obs"] for x in sub])
            l_state = np.array([L_BASE * (1 + beta * x["V"]) for x in sub])
            line = [f"   lead {band:5}"]
            for name, f in rules.items():
                act = np.array([f(x) for x in sub])
                vals = []
                for loss in (l_state, np.full(len(sub), L_BASE)):
                    e_rule = (act * C).sum() + ((~act & obs) * loss).sum()
                    e_ref = min((obs * loss).sum(), len(sub) * C)
                    e_perf = obs.sum() * C
                    vals.append((e_ref - e_rule) / (e_ref - e_perf))
                line.append(f"{name}: acts {int(act.sum()):5d}, V_state {vals[0]:6.3f}, V_const {vals[1]:6.3f}")
            print(" | ".join(line))
        print()


if __name__ == "__main__":
    main()
