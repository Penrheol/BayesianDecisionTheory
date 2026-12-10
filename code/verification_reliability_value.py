"""
verification_reliability_value.py  (2026-12-02, RSPA-2026-0776 revision,
Referee 1 comment 4 and minor comment 3)

For raw ENS and CAL (the paper's configuration: isotonic, lead-tapered causal
smoothing w_max = 7, PAVA projection across categories, leave-one-event-out
over Ditwah, Mandous, Burevi, Gaja), pooled and per held-out event:

  1. Brier score and its Murphy decomposition, BS = REL - RES + UNC, with
     probabilities binned in tenths (the binned decomposition has a small
     within-bin residual, reported);
  2. reliability diagrams for P(>=Amber) and P(>=Red), with bin counts;
  3. relative economic value V against the user's threshold alpha = C/L
     (Richardson 2000): act when p >= alpha. For raw ENS the envelope over
     all decision thresholds is also given, so raw ENS is not handicapped by
     its miscalibration;
  4. event-level bootstrap (resampling the four events with replacement)
     for the Brier scores, the Brier skill of CAL over raw ENS, and V at the
     tier thresholds (Amber 0.50, 0.30; Red 0.10).

Outputs (Bayes Paper 1 - Ditwah/Reviews/):
  verification_reliability_value_v1.txt
  fig_reliability_v1.png, fig_value_curves_v1.png
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, ".")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.isotonic import isotonic_regression  # noqa: E402

from cal_smoothed import add_tapered_smoothed_fraction  # noqa: E402
from cal_smoothed_sweep import get_event_data  # noqa: E402
from four_category_calibration import CUM_THRESHOLDS, HISTORICAL_EVENTS  # noqa: E402
from four_event_cal_vs_ens import isotonic_cal_fit_predict  # noqa: E402

OUTDIR = os.path.join("Bayes Paper 1 - Ditwah", "Reviews")
EVENTS = ["ditwah"] + HISTORICAL_EVENTS
CATS = ["Amber", "Red"]
BINS = np.linspace(0, 1, 11)
TIERS = {"Amber": [0.50, 0.30], "Red": [0.10]}
ALPHAS = np.round(np.arange(0.02, 0.91, 0.01), 2)


def build():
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
            rows.append({"event": held, "lead": r["lead"],
                         "raw": {c: float((m >= CUM_THRESHOLDS[c]).mean()) for c in CATS},
                         "cal": {"Amber": float(proj[i, 1]), "Red": float(proj[i, 2])},
                         "obs": {c: int(r["observed_mm"] >= CUM_THRESHOLDS[c]) for c in CATS}})
    return rows


def decomposition(p, o):
    bs = np.mean((p - o) ** 2)
    idx = np.clip(np.digitize(p, BINS[1:-1]), 0, len(BINS) - 2)
    ob = o.mean()
    rel = res = 0.0
    for k in range(len(BINS) - 1):
        s = idx == k
        if s.any():
            nk, pk, ok = s.sum(), p[s].mean(), o[s].mean()
            rel += nk * (pk - ok) ** 2
            res += nk * (ok - ob) ** 2
    rel, res = rel / len(p), res / len(p)
    unc = ob * (1 - ob)
    return bs, rel, res, unc, bs - (rel - res + unc)


def value(p, o, alpha, thr=None):
    """Relative economic value for a user with C/L = alpha acting when p >= thr (default alpha)."""
    thr = alpha if thr is None else thr
    act = p >= thr
    s = o.mean()
    h = (act & (o == 1)).sum() / max((o == 1).sum(), 1)
    f = (act & (o == 0)).sum() / max((o == 0).sum(), 1)
    e_clim = min(alpha, s)
    e_fc = f * alpha * (1 - s) - h * s * (1 - alpha) + s
    e_perf = alpha * s
    return (e_clim - e_fc) / (e_clim - e_perf)


def envelope(p, o, alpha):
    return max(value(p, o, alpha, t) for t in np.unique(np.concatenate([p, [1.01]])))


def arrays(rows, kind, c):
    return np.array([r[kind][c] for r in rows]), np.array([r["obs"][c] for r in rows])


def main():
    rows = build()
    out = [f"{len(rows)} records (per category), events: {', '.join(EVENTS)}\n"]

    out.append("Brier score decomposition (BS = REL - RES + UNC; probabilities binned in tenths)")
    out.append(f"{'cat':6}{'set':10}{'kind':5}{'BS':>8}{'REL':>8}{'RES':>8}{'UNC':>8}{'resid':>8}")
    for c in CATS:
        for ev in ["pooled"] + EVENTS:
            sub = rows if ev == "pooled" else [r for r in rows if r["event"] == ev]
            for kind in ("raw", "cal"):
                p, o = arrays(sub, kind, c)
                bs, rel, res, unc, resid = decomposition(p, o)
                out.append(f"{c:6}{ev:10}{kind:5}{bs:8.4f}{rel:8.4f}{res:8.4f}{unc:8.4f}{resid:8.4f}")
    out.append("")

    # reliability diagrams
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), constrained_layout=True)
    for ax, c in zip(axes, CATS):
        for kind, col, lab in (("raw", "#9aa3b2", "Raw ENS"), ("cal", "#1f5fbf", "CAL")):
            p, o = arrays(rows, kind, c)
            idx = np.clip(np.digitize(p, BINS[1:-1]), 0, len(BINS) - 2)
            xs, ys, ns = [], [], []
            for k in range(len(BINS) - 1):
                s = idx == k
                if s.sum() >= 20:
                    xs.append(p[s].mean()); ys.append(o[s].mean()); ns.append(s.sum())
            ax.plot(xs, ys, "o-", color=col, label=lab, ms=4)
            for x, y, n in zip(xs, ys, ns):
                ax.annotate(f"{n}", (x, y), textcoords="offset points", xytext=(4, -10 if kind == "raw" else 5),
                            fontsize=6.5, color=col)
        ax.plot([0, 1], [0, 1], "--", color="#555", lw=0.8)
        p, o = arrays(rows, "cal", c)
        ax.axhline(o.mean(), color="#bbb", lw=0.7, ls=":")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel(f"Forecast probability, {'100' if c == 'Amber' else '150'} mm or more in 72 h")
        ax.set_ylabel("Observed frequency")
        ax.text(0.03, 0.95, f"({'a' if c == 'Amber' else 'b'}) {c}", transform=ax.transAxes, va="top")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(os.path.join(OUTDIR, "fig_reliability_v1.png"), dpi=300)

    # value curves
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    out.append("Relative economic value V(alpha), pooled (act when p >= alpha); raw envelope = best raw threshold")
    for ax, c in zip(axes, CATS):
        pr, o = arrays(rows, "raw", c)
        pc, _ = arrays(rows, "cal", c)
        vr = [value(pr, o, a) for a in ALPHAS]
        ve = [envelope(pr, o, a) for a in ALPHAS]
        vc = [value(pc, o, a) for a in ALPHAS]
        ax.plot(ALPHAS, vc, color="#1f5fbf", label="CAL")
        ax.plot(ALPHAS, vr, color="#9aa3b2", label="Raw ENS, act at p ≥ C/L")
        ax.plot(ALPHAS, ve, color="#9aa3b2", ls="--", label="Raw ENS, best threshold")
        for t in TIERS[c]:
            ax.axvline(t, color="#888", lw=0.7, ls=":")
        ax.axhline(0, color="#555", lw=0.6)
        ax.set_ylim(-0.3, 0.8); ax.set_xlim(0, 0.9)
        ax.set_xlabel("User's cost–loss ratio C/L"); ax.set_ylabel("Relative economic value")
        ax.text(0.03, 0.95, f"({'a' if c == 'Amber' else 'b'}) {c}", transform=ax.transAxes, va="top")
        ax.legend(loc="upper right", fontsize=7.5, frameon=False)
        best = int(np.argmax(vc))
        out.append(f"  {c}: CAL peak V={vc[best]:.3f} at C/L={ALPHAS[best]:.2f}; raw peak V={max(vr):.3f}; "
                   f"raw envelope peak={max(ve):.3f}")
        for t in TIERS[c]:
            out.append(f"     at C/L={t:.2f}: CAL {value(pc, o, t):.3f}, raw {value(pr, o, t):.3f}, "
                       f"raw envelope {envelope(pr, o, t):.3f}")
        pos = [a for a, v1, v2 in zip(ALPHAS, vc, ve) if v1 > v2 + 1e-9]
        out.append(f"     C/L values where CAL beats the raw envelope: "
                   f"{(min(pos), max(pos)) if pos else 'none'} ({len(pos)} of {len(ALPHAS)})")
    fig.savefig(os.path.join(OUTDIR, "fig_value_curves_v1.png"), dpi=300)
    out.append("")

    # event-level bootstrap
    rng = np.random.default_rng(20261202)
    B = 2000
    by_ev = {e: [r for r in rows if r["event"] == e] for e in EVENTS}
    out.append(f"Event-level bootstrap ({B} resamples of the 4 events, with replacement); 5-95% intervals")
    for c in CATS:
        stats = {"BS raw": [], "BS cal": [], "BSS cal vs raw": []}
        for t in TIERS[c]:
            stats[f"V cal @{t}"] = []
        for _ in range(B):
            pick = rng.choice(EVENTS, size=len(EVENTS), replace=True)
            sub = [r for e in pick for r in by_ev[e]]
            pr, o = arrays(sub, "raw", c)
            pc, _ = arrays(sub, "cal", c)
            br, bc = np.mean((pr - o) ** 2), np.mean((pc - o) ** 2)
            stats["BS raw"].append(br); stats["BS cal"].append(bc); stats["BSS cal vs raw"].append(1 - bc / br)
            for t in TIERS[c]:
                stats[f"V cal @{t}"].append(value(pc, o, t))
        pr, o = arrays(rows, "raw", c)
        pc, _ = arrays(rows, "cal", c)
        point = {"BS raw": np.mean((pr - o) ** 2), "BS cal": np.mean((pc - o) ** 2)}
        point["BSS cal vs raw"] = 1 - point["BS cal"] / point["BS raw"]
        for t in TIERS[c]:
            point[f"V cal @{t}"] = value(pc, o, t)
        for k, v in stats.items():
            lo, hi = np.percentile(v, [5, 95])
            out.append(f"  {c:6}{k:16} {point[k]:7.4f}  [{lo:7.4f}, {hi:7.4f}]")
        for e in EVENTS:
            pr, o = arrays(by_ev[e], "raw", c)
            pc, _ = arrays(by_ev[e], "cal", c)
            out.append(f"     held-out {e:8}: BS raw {np.mean((pr - o) ** 2):.4f}, BS cal {np.mean((pc - o) ** 2):.4f}, "
                       f"n={len(o)}, base rate {o.mean():.3f}")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(OUTDIR, "verification_reliability_value_v1.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
