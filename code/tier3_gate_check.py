"""
tier3_gate_check.py  (2026-12-02, RSPA-2026-0776 revision, task 8)

Checks how the dynamic Tier 3 threshold behaves against the calibrated
probabilities, with and without a signal gate.

Problem found earlier (Ampara, 1 Nov): isotonic CAL never returns P(>=Red)
below its zero-member value (0.0789), while the dynamic threshold
p*(t) = max(0.10 / [1 + 1.5 V(t) 0.9], 0.05) drops below 0.0789 once
V(t) > ~0.20. Tier 3 then "fires" with no forecast signal at all.

Gate (as used for Fiji): Tier 3 needs at least one raw ensemble member at or
above 150 mm in the 72 h window as well as CAL P(>=Red) >= p*(t).

For the five profiled districts and the paper's landfall target (72 h
ending 27 Nov 00 UTC) this prints, for each initialisation 12-26 Nov:
V(t) on the initialisation date, dynamic p*(t), CAL P(>=Red), the raw
member count >= 150 mm, and the four decisions (static/dynamic, gated or
not). It also reports, over the whole November surface (all targets,
19 districts), how often the ungated dynamic Tier 3 fires with zero
members, and the first sustained crossing under each rule.

Sustained crossing = the paper's convention (stays above p* from that
initialisation to the last one). Real-time first crossing is also given.
"""
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, ".")
from cal_smoothed_sweep import get_event_data  # noqa: E402
from ditwah_cal_trajectory_v2 import build_ditwah_cal_surface_v2  # noqa: E402
from ditwah_dynamic_t3 import PROFILED_DISTRICTS, dynamic_t3_pstar, get_v_series  # noqa: E402

RED_MM = 150.0
P_STATIC = 0.10
TARGET = datetime(2025, 11, 27)


def main():
    surf = build_ditwah_cal_surface_v2(verbose=False)
    ev = get_event_data()["ditwah"]
    members = {(r["district"], r["target"], r["lead"]): int((np.asarray(r["member_totals"]) >= RED_MM).sum())
               for r in ev}
    cal_floor = min(v["P_Red"] for d in surf for v in surf[d].values())
    print(f"CAL zero-signal floor for P(>=Red): {cal_floor:.4f}\n")

    def first_sustained(rows, key):
        for i in range(len(rows)):
            if all(r[key] for r in rows[i:]):
                return rows[i]["init"]
        return None

    def first_any(rows, key):
        for r in rows:
            if r[key]:
                return r["init"]
        return None

    summary = []
    for d in PROFILED_DISTRICTS:
        v_series, _ = get_v_series(d)
        rows = []
        for (init, tgt), val in sorted(surf[d].items()):
            if tgt != TARGET:
                continue
            v = v_series.get(init.date())
            if v is None:
                continue
            p_dyn = dynamic_t3_pstar(v)
            m = members[(d, TARGET, val["lead"])]
            p = val["P_Red"]
            rows.append({"init": init.date(), "V": v, "p_dyn": p_dyn, "P": p, "m": m,
                         "static": p >= P_STATIC, "dyn": p >= p_dyn,
                         "static_g": p >= P_STATIC and m > 0, "dyn_g": p >= p_dyn and m > 0})
        print(f"== {d} (target 72 h ending 27 Nov)")
        print("   init     V(t)  p*dyn   CAL P(Red)  members>=150  static dyn | gated: static dyn")
        for r in rows:
            print(f"   {r['init']:%d %b}  {r['V']:5.2f}  {r['p_dyn']:.3f}  {r['P']:9.3f}  {r['m']:12d}  "
                  f"{'Y' if r['static'] else '.':>6} {'Y' if r['dyn'] else '.':>3} | "
                  f"{'Y' if r['static_g'] else '.':>13} {'Y' if r['dyn_g'] else '.':>3}")
        s = {k: first_sustained(rows, k) for k in ("static", "dyn", "static_g", "dyn_g")}
        f = {k: first_any(rows, k) for k in ("static", "dyn", "static_g", "dyn_g")}
        print(f"   sustained crossing: static {s['static']}, dynamic {s['dyn']}, "
              f"gated static {s['static_g']}, gated dynamic {s['dyn_g']}")
        print(f"   first crossing:     static {f['static']}, dynamic {f['dyn']}, "
              f"gated static {f['static_g']}, gated dynamic {f['dyn_g']}\n")
        summary.append((d, s, f))

    # whole-month check, all districts and targets
    n = n_fire = n_fire_zero = 0
    for d, sd in surf.items():
        try:
            v_series, _ = get_v_series(d)
        except Exception:  # noqa: BLE001
            continue
        for (init, tgt), val in sd.items():
            v = v_series.get(init.date())
            if v is None:
                continue
            m = members.get((d, tgt, val["lead"]))
            if m is None:
                continue
            n += 1
            if val["P_Red"] >= dynamic_t3_pstar(v):
                n_fire += 1
                n_fire_zero += (m == 0)
    print(f"Whole November, 19 districts, all targets and leads: {n} forecasts; ungated dynamic Tier 3 fires in "
          f"{n_fire} ({n_fire / n:.1%}); of these {n_fire_zero} ({n_fire_zero / max(n_fire, 1):.1%}) have no member "
          f">= 150 mm.")


if __name__ == "__main__":
    main()
