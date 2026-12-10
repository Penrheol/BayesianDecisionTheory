"""
Per-district ERA5-Land bias correction, derived from a real cross-check
against blend60 CML+NBRI observations for the one event where both exist
(Ditwah, Nov 2025). See the chat record for the full cross-check output;
summarised here.

>>> EXPLICIT ASSUMPTION, STATED ONCE, CLEARLY <<<
This correction is estimated from a SINGLE event and applied to THREE
different, independent events (MANDOUS Dec 2022, BUREVI Dec 2020, GAJA
Nov 2018) at the user's explicit direction ("I think we can apply the
Ditwah-derived bias correction"), on the reasoning that this is a
reanalysis aimed at understanding CAL vs raw ENS forecast skill, where a
consistent (if imperfect) ground-truth correction is more useful than
none. This is a real, stated assumption -- not a guarantee the same bias
magnitude holds in different seasons/years/storm types -- and should be
reported as such wherever these three events' verification results are
used.

>>> INDEPENDENT CHECK ATTEMPTED, RESULT: ASSUMPTION NOT CONFIRMED <<<
NOAA/NCEI ISD station data (isd_cross_check.py) was pulled to test this
transferability assumption directly. GAJA and BUREVI turned out to have
too few ISD reports that specific month (a real archive gap, e.g.
Ratnapura's Nov 2018 file has only 111 raw obs vs. 240 expected) to
compute any usable per-event ratio. MANDOUS did yield real per-event
ratios at 8 districts -- and they CONTRADICT transferability rather than
support it: e.g. Ratnapura's real Mandous ratio is 0.95 (ERA5-Land
essentially accurate), versus 0.49 (a 2x underestimate) borrowed from
Ditwah; several dry-zone districts (Mannar 8.47x, Colombo 6.51x,
Anuradhapura 3.85x) show ERA5-Land underestimating far more severely
during Mandous than during Ditwah. Sample sizes are small (n=3-7 point-
station high-rain days, vs. blend60's n=14-24 areal-average days), so
these aren't swapped in as a "better" correction -- but they are real
evidence that the per-district bias factor is event/regime-dependent,
not a stable multiplier. This sharpens (does not remove) the caveat
above: results for MANDOUS/BUREVI/GAJA should be read as using a
best-available, explicitly imperfect ground-truth correction, not a
validated one.

Cross-check method: for each district, compared blend60's real 72h
rolling total against ERA5-Land's (deaccumulated, day-reset-corrected)
72h rolling total on every day blend60 recorded >50mm (i.e. actual high-
rain days, avoiding division-by-near-zero noise), across all of November
2025. Ratio = median(ERA5-Land / blend60) on those high-rain days.

Districts with fewer than 3 qualifying high-rain days (mostly the dry
north: Jaffna, Kilinochchi, Mannar, Mullaitivu, Puttalam, Trincomalee,
Vavuniya, Kurunegala -- the same districts blend60 recorded ~zero rain
in all month) have NO usable correction estimate: blend60 itself appears
to have little to no real signal there (likely a gauge-coverage gap,
NBRI's network being built for landslide-risk hill/wet-zone districts,
not the dry zone), so there's nothing reliable to calibrate against.
These are left uncorrected (correction factor = 1.0).

Anuradhapura is the one district where ERA5-Land came out HIGHER than
blend60 (ratio 2.62, not <1): this looks like a blend60 coverage gap
(dry zone, no real gauge signal) rather than an ERA5-Land error, so it is
also left uncorrected rather than scaled down.

For every other district (wet-zone, hill-country, south coast -- ratio
consistently in the 0.14-0.54 range, i.e. ERA5-Land underestimating
real extreme rainfall by roughly half to a fifth), the correction factor
is 1/ratio, applied multiplicatively to ERA5-Land's raw mm values.
"""

# {district: (median_ratio_high_rain_days, n_high_rain_days, correlation)}
# -- the raw cross-check numbers, kept alongside the correction factor so
# reliability (n, correlation) is always visible, not just the number.
DITWAH_CROSSCHECK = {
    "Ampara":       (0.43, 14,  0.94),
    "Anuradhapura": (2.62,  4,  0.76),   # NOT corrected -- see docstring
    "Badulla":      (0.35, 14,  0.94),
    "Batticaloa":   (0.49, 14,  0.97),
    "Colombo":      (0.48, 21,  0.21),   # weak correlation -- lower-confidence correction
    "Galle":        (0.54, 19,  0.90),
    "Gampaha":      (0.14,  8, -0.09),   # weak correlation, small n -- lower-confidence correction
    "Hambantota":   (0.21, 20,  0.36),
    "Jaffna":       (None,  0,  None),
    "Kalutara":     (0.41, 23,  0.89),
    "Kandy":        (0.42, 20,  0.93),
    "Kegalle":      (0.53, 21,  0.78),
    "Kilinochchi":  (None,  0,  None),
    "Kurunegala":   (None,  0,  0.79),
    "Mannar":       (None,  0,  None),
    "Matale":       (0.53, 18,  0.85),
    "Matara":       (0.22, 24,  0.78),
    "Monaragala":   (0.34, 14,  0.65),
    "Mullaitivu":   (None,  0,  None),
    "Nuwara Eliya": (0.39, 20,  0.95),
    "Polonnaruwa":  (0.34, 16,  0.80),
    "Puttalam":     (None,  0,  None),
    "Ratnapura":    (0.49, 21,  0.79),
    "Trincomalee":  (None,  0,  0.65),
    "Vavuniya":     (None,  0,  None),
}

# Districts where the raw ratio should NOT be used to derive a correction
# (either no usable estimate, or ratio >= 1 suggesting a blend60 coverage
# gap rather than an ERA5-Land underestimate).
_NO_CORRECTION = {d for d, (r, n, c) in DITWAH_CROSSCHECK.items() if r is None or r >= 1.0}


def correction_factor(district):
    """Multiplicative factor to apply to raw ERA5-Land mm values.
    Returns 1.0 (no correction) for districts with no reliable estimate
    or where ERA5-Land wasn't found to underestimate."""
    if district in _NO_CORRECTION:
        return 1.0
    ratio, n, corr = DITWAH_CROSSCHECK[district]
    return 1.0 / ratio


def apply_correction(district, value_mm):
    return value_mm * correction_factor(district)


if __name__ == "__main__":
    print(f"{'district':<14}{'n_high':>8}{'ratio':>8}{'corr':>8}{'factor_applied':>16}")
    for d, (r, n, c) in DITWAH_CROSSCHECK.items():
        factor = correction_factor(d)
        flag = "" if d not in _NO_CORRECTION else "  (uncorrected)"
        r_str = f"{r:.2f}" if r is not None else "n/a"
        c_str = f"{c:.2f}" if c is not None else "n/a"
        print(f"{d:<14}{n:>8}{r_str:>8}{c_str:>8}{factor:>16.2f}{flag}")
