"""
build_figure_s5_reliability_value.py  (2026-12-03, RSPA-2026-0776 revision)

Supplementary Figure S5: (a, b) reliability diagrams for P(>=Amber) and
P(>=Red), raw ENS and CAL, pooled leave-one-event-out over the four storms,
with the number of forecasts in each probability bin shown as bars on a log
scale beneath; (c, d) relative economic value against the user's C/L for CAL,
raw ENS acted on at p >= C/L, and raw ENS with the best threshold for each C/L.
Same records and functions as verification_reliability_value.py (imported).
Writes Bayes Paper 1 - Ditwah/Reviews/figure_S5_reliability_value_v1.png.
"""
import os
import sys

import numpy as np

sys.path.insert(0, ".")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from verification_reliability_value import ALPHAS, BINS, CATS, OUTDIR, TIERS, arrays, build, envelope, value  # noqa: E402

COL = {"raw": "#8c96a8", "cal": "#1f5fbf"}


def main():
    rows = build()
    fig = plt.figure(figsize=(10, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[3.0, 0.9, 2.6])
    for j, c in enumerate(CATS):
        ax = fig.add_subplot(gs[0, j])
        axh = fig.add_subplot(gs[1, j], sharex=ax)
        width = 0.042
        for k, (kind, lab) in enumerate((("raw", "Raw ENS"), ("cal", "CAL"))):
            p, o = arrays(rows, kind, c)
            idx = np.clip(np.digitize(p, BINS[1:-1]), 0, len(BINS) - 2)
            xs, ys, counts = [], [], []
            for b in range(len(BINS) - 1):
                s = idx == b
                counts.append(s.sum())
                if s.sum() >= 20:
                    xs.append(p[s].mean())
                    ys.append(o[s].mean())
            ax.plot(xs, ys, "o-", color=COL[kind], label=lab, ms=4, lw=1.8)
            centres = (BINS[:-1] + BINS[1:]) / 2 + (k - 0.5) * width
            axh.bar(centres, np.maximum(counts, 0.8), width=width, color=COL[kind])
        ax.plot([0, 1], [0, 1], "--", color="#444", lw=0.8)
        _, o = arrays(rows, "cal", c)
        ax.axhline(o.mean(), color="#aaa", lw=0.7, ls=":")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Observed frequency")
        ax.tick_params(labelbottom=False)
        ax.text(0.03, 0.95, f"({'a' if j == 0 else 'b'}) {c}: {'100' if c == 'Amber' else '150'} mm or more in 72 h",
                transform=ax.transAxes, va="top", fontsize=9.5)
        ax.legend(loc="lower right", fontsize=8.5, frameon=False)
        axh.set_yscale("log")
        axh.set_ylim(1, 1e5)
        axh.set_yticks([10, 1000, 100000])
        axh.set_ylabel("Forecasts", fontsize=8.5)
        axh.set_xlabel("Forecast probability")

        ax2 = fig.add_subplot(gs[2, j])
        pr, o = arrays(rows, "raw", c)
        pc, _ = arrays(rows, "cal", c)
        ax2.plot(ALPHAS, [value(pc, o, a) for a in ALPHAS], color=COL["cal"], lw=1.8, label="CAL")
        ax2.plot(ALPHAS, [value(pr, o, a) for a in ALPHAS], color=COL["raw"], lw=1.4,
                 label="Raw ENS, act when fraction ≥ C/L")
        ax2.plot(ALPHAS, [envelope(pr, o, a) for a in ALPHAS], color=COL["raw"], lw=1.4, ls="--",
                 label="Raw ENS, best threshold for each C/L")
        for t in TIERS[c]:
            ax2.axvline(t, color="#888", lw=0.7, ls=":")
        ax2.axhline(0, color="#444", lw=0.6)
        ax2.set_xlim(0, 0.9)
        ax2.set_ylim(-0.3, 0.6)
        ax2.set_xlabel("User's cost–loss ratio C/L")
        ax2.set_ylabel("Relative economic value")
        ax2.text(0.03, 0.95, f"({'c' if j == 0 else 'd'}) {c}", transform=ax2.transAxes, va="top", fontsize=9.5)
        ax2.legend(loc="upper right", fontsize=7.8, frameon=False)
    out = os.path.join(OUTDIR, "figure_S5_reliability_value_v1.png")
    fig.savefig(out, dpi=300)
    print("Saved", out)


if __name__ == "__main__":
    main()
