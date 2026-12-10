# Section 8.9 / Figure 7 recomputation: real 24h ENS-vs-blend60 verification

Script: `ditwah_verification_24h.py`. Real data only (ECMWF IFS ENS
operational forecast + CML+NBRI blend60 observations, both already in
`Data/`), no synthetic values. Reuses `ditwah_data_ingestion.py`'s loaders
with `window_hours=24` instead of 72.

## Why this was run

Figure 7 (Section 8.9, v52) has no backing script anywhere in this
project. A first attempt to check its numbers (`ditwah_interim_verification_results.md`)
applied the wrong threshold definition — the 72h/100mm DoM operational
threshold used elsewhere in the paper — and found Kegalle's exceedance
count diverging sharply from Ratnapura's (13/28 vs 18/28). David clarified
the 24h window is intentional (post-event verification of the forecast
itself, a different and legitimate analysis from the 72h DoM-threshold
framework). This script redoes the check on that correct basis.

## Day-boundary convention (explicit, unresolved)

A "day" here is the blend60 hour-ending window (D 01:00, D+1 00:00].
This is one defensible convention, not confirmed to be the one used to
build the original Figure 7 — a different UTC/local-time day boundary
could shift any single day's total across a threshold, changing counts
by roughly ±1 day. Flagged, not resolved.

## Thresholds (two real options, both reported — exact source of the
## original Figure 7's thresholds is still not confirmed)

- **Figure-read**: Ratnapura Amber=14mm/Red=24mm, Kegalle Amber=13mm/Red=23mm
  — read directly off the embedded Figure 7 image's dashed threshold
  lines. Approximate, not from a documented formula.
- **P80/P95**: per-district climatological percentiles of the real
  30-day Nov-2025 blend60 series itself (Ratnapura P80=71.3mm/P95=164.8mm;
  Kegalle P80=56.2mm/P95=88.0mm) — a fully transparent, real-data-derived
  alternative, consistent with the paper's own stated fallback methodology
  (Section 5.1).

## Results at the figure-read thresholds (the ones that should match Figure 7)

| | Ratnapura Amber | Kegalle Amber | Ratnapura Red | Kegalle Red |
|---|---|---|---|---|
| Observed exceedance (of 30 days) | 20 (66.7%) | 19 (63.3%) | 16 (53.3%) | 16 (53.3%) |
| Brier | 0.241 | 0.199 | 0.283 | 0.295 |
| AUC | 0.846 | 0.841 | 0.868 | 0.784 |
| Mean fcst P, pre-TC (1-22 Nov) | 0.260 | 0.304 | 0.070 | 0.094 |
| Mean fcst P, TC period (23-30 Nov) | 0.696 | 0.719 | 0.524 | 0.558 |
| Observed freq, pre-TC | 0.617 | 0.567 | 0.450 | 0.467 |
| Observed freq, TC period | 0.778 | 0.778 | 0.778 | 0.667 |
| Reliability: obs freq when fcst P<0.20 | 0.425 | 0.424 | 0.350 | 0.345 |

## Comparison against the paper's stated Section 8.9 numbers

| Claim in text | Paper states | Recomputed |
|---|---|---|
| Amber exceedance, both districts | 62% (18/30), identical | Ratnapura 66.7% (20/30), Kegalle 63.3% (19/30) — close to each other, not identical, both somewhat above 62% |
| Pre-TC mean forecast P | 0.19-0.39 | 0.260 (Ratnapura), 0.304 (Kegalle) — inside the stated range |
| TC-period mean forecast P | 0.53-0.72 | 0.696 (Ratnapura), 0.719 (Kegalle) — inside/at the edge of the stated range |
| Reliability, P<0.20 bin, both districts | ~44% | 42.5% (Ratnapura), 42.4% (Kegalle) — very close, both districts genuinely near-identical here |

## Bottom line

This is a materially better match than the earlier 72h-based check. With
the correct (24h, per-district) threshold basis, the paper's pre-TC/TC
forecast-probability ranges and the reliability-diagram finding both
reproduce closely, and the two districts' Amber exceedance rates are
genuinely close to each other (66.7% / 63.3%), unlike the 72h check's
67% / 46% split. The exact "18 of 30, identical" figure isn't hit — this
recomputation gets 20 and 19 — but that gap is within the range a ±1-day
boundary-convention difference could plausibly explain, not the same
order of discrepancy the 72h check surfaced.

**What's still open:** the exact mm thresholds used for the original
Figure 7 are read off the image, not confirmed from a documented source,
and the exact day-boundary convention is unconfirmed. Both would need to
be recovered (from David or an original script, if one exists elsewhere)
to close this out completely. Absent that, this script is now the
project's best real, rerunnable approximation of Section 8.9/Figure 7,
and it substantially — though not exactly — supports the text's claims.
