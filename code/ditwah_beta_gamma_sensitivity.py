"""
ditwah_beta_gamma_sensitivity.py -- David, 2026-07-20: "let's look at the
sensitivity of our landslide vulnerability -- how it compares with
published NBRI/NBRO information."

REAL, PREVIOUSLY UNDETECTED GAP FOUND WHILE BUILDING THIS: the paper's
own Section 9.5 ("Sensitivity analysis and parameter robustness") makes
specific quantitative claims -- "For beta in [1.0, 2.0], V(t)=1 crossing
dates shift by less than +/-2 days and dynamic advance warning at
Ratnapura shifts by +/-1.5 days... For gamma_API in [0.80, 0.90], V(t)=1
crossing dates shift by 1-3 days" -- with NO backing script anywhere in
this project (same class of defect as Figures 1/4/6/7, CLAUDE.md Rule 5:
finding one instance should trigger auditing for the same defect
elsewhere; this one had been missed). This script is that real,
rerunnable source.

METHOD: real ERA5-Land Oct+Nov 2025 API/V(t), reusing
compute_vt_table4.build_api_series() (now accepting a gamma_api override,
added here) for the paper's own real 5 profiled central-highlands
districts (Ratnapura, Kegalle, Kandy, Kalutara, Matale -- landslide-
vulnerable terrain, per the caveat added 2026-07-20 to
ditwah_dynamic_t3.py). For each (beta, gamma_api) combination swept
across the paper's own tested ranges (beta in [1.0, 2.0], gamma_api in
[0.80, 0.90]), computes per district:
  - V(t)>=1 crossing date (real, sustained-crossing convention, matching
    compute_vt_table4.py's own method)
  - The REAL Tier 3/NBRI dynamic-threshold FLOOR-crossing date: the
    first real calendar date from which p*(t) = max(p_base/(1+beta*V(t)*
    (1-p_base)), p_floor) stays AT the floor (0.05) continuously through
    landfall -- i.e. V(t) sustains above V_floor(beta) =
    (p_base/p_floor - 1)/(beta*(1-p_base)).

EXTERNAL VALIDATION ANCHOR, REAL: NBRI's own real, documented Ditwah
activation date is 18 November 2025 (paper Section 8.4, "NBRI initiated
district-level landslide risk assessments on 18 November -- nine days
before landfall... implicitly equivalent to a very low p* ~= 0.04-0.08
on rainfall probability"). This is an independent, real fact about what
NBRI (Sri Lanka's own landslide-warning agency) actually did -- not
derived from this project's own model -- and gives a genuine external
check: does the beta/gamma-swept floor-crossing date bracket 18 Nov, and
does it do so ROBUSTLY (not just at the single preliminary beta=1.5),
across the tested range?

REAL PUBLISHED NBRO/JICA COMPARISON, per David's request: Wada et al.
2021 (paper reference [33], "Study on Landslide Early Warning by Using
Rainfall Indices in Sri Lanka", Springer, real published book chapter)
report a real critical Soil Water Index (SWI) value of ~112 (JICA-NBRO's
own tank-model antecedent-rainfall index, correlated against 6 years of
historical landslide records at 25 real gauging stations), found to vary
regionally -- higher in the wetter south-west than the drier north/
south. NOTE, stated explicitly rather than glossed over: SWI and this
project's V(t) are NOT directly numerically comparable -- SWI is an
absolute tank-model index in NBRO's own units; V(t) = API(t)/API_critical
is a dimensionless ratio normalised to 1.0 at each district's own
retrospectively-identified critical antecedent state (paper Section 4.5,
already flagged in Section 9.2 as this demonstration's real limitation
vs. Wada's independently-calibrated approach). What IS comparable, and
checked here: (a) the qualitative real finding that critical antecedent-
rainfall values vary regionally/by district (both approaches assume
this, structurally); (b) whether this project's own real, independently-
derived API_critical values (retrospective, calibrated to 17 Nov 2025
landslide deaths) are internally consistent with known Sri Lankan
rainfall geography in the same DIRECTION Wada et al. report (wetter
south-west/central-highlands districts should show higher absolute
API_critical than drier districts, since more antecedent rain is needed
before the SAME index construction reaches a comparable saturation
state) -- checked directly against this project's own real API_critical
values for all 25 districts (ditwah_dynamic_t3.py's own printed output).
"""
import sys
sys.path.insert(0, ".")
from datetime import datetime, timedelta

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compute_vt_table4 import build_api_series, ALL_DISTRICTS
from district_grid_mapping import BLEND60_DISTRICTS_VERIFIED

P_BASE = 0.10
P_FLOOR = 0.05
REF_DATE = datetime(2025, 11, 17).date()
LANDFALL_DATE = datetime(2025, 11, 27).date()
NBRI_ACTIVATION_DATE = datetime(2025, 11, 18).date()  # real, paper Section 8.4

PROFILED_DISTRICTS = ["Ratnapura", "Kegalle", "Kandy", "Kalutara", "Matale"]

BETA_SWEEP = [1.0, 1.25, 1.5, 1.75, 2.0]   # paper's own real tested range, Section 9.5
GAMMA_SWEEP = [0.80, 0.85, 0.90]            # paper's own real tested range, Section 9.5


def v_floor_threshold(beta):
    """V(t) level at which the dynamic threshold reaches its real floor
    (0.05), per Section 4.6's own formula."""
    return (P_BASE / P_FLOOR - 1) / (beta * (1 - P_BASE))


def sustained_crossing_date(all_days, v_series, threshold, up_to=LANDFALL_DATE):
    """Real 'sustained crossing' convention already used throughout this
    project: earliest date from which V(t) stays >= threshold continuously
    through landfall. Returns None if never sustained."""
    days_up_to = [d for d in all_days if d <= up_to]
    if v_series.get(up_to, -np.inf) < threshold:
        return None
    crossing = up_to
    for d in reversed(days_up_to):
        if v_series.get(d, -np.inf) >= threshold:
            crossing = d
        else:
            break
    return crossing


def main():
    print(f"Real beta/gamma sensitivity sweep: beta in {BETA_SWEEP}, gamma_API in {GAMMA_SWEEP}")
    print(f"Real external anchor: NBRI's own documented Ditwah landslide-risk activation date = "
          f"{NBRI_ACTIVATION_DATE} (paper Section 8.4, 9 real days before landfall)\n")

    # Cache API series per gamma (independent of beta -- beta only affects
    # the derived threshold, not V(t) itself).
    api_cache = {}
    for gamma in GAMMA_SWEEP:
        print(f"Loading real ERA5-Land API series at gamma_API={gamma}...")
        all_days, API = build_api_series(ALL_DISTRICTS, gamma_api=gamma)
        api_cache[gamma] = (all_days, API)

    results = {}  # (beta, gamma, district) -> {"v1_crossing":, "floor_crossing":}
    for gamma in GAMMA_SWEEP:
        all_days, API = api_cache[gamma]
        for district in PROFILED_DISTRICTS:
            api_critical = API[district].get(REF_DATE)
            v_series = {d: API[district][d] / api_critical for d in all_days}
            v1_crossing = sustained_crossing_date(all_days, v_series, 1.0)
            for beta in BETA_SWEEP:
                v_floor = v_floor_threshold(beta)
                floor_crossing = sustained_crossing_date(all_days, v_series, v_floor)
                results[(beta, gamma, district)] = {
                    "v1_crossing": v1_crossing, "floor_crossing": floor_crossing,
                    "v_floor": v_floor, "v_at_landfall": v_series[LANDFALL_DATE],
                }

    # ---- Print real summary table: floor-crossing lead time (days before
    # landfall) per beta, at the paper's own default gamma=0.85 ----
    print(f"\n{'='*100}")
    print(f"Real T3/NBRI floor-crossing date by beta (gamma_API=0.85, the paper's default)")
    print(f"{'='*100}")
    print(f"{'beta':<8}{'V_floor':<10}" + "".join(f"{d[:10]:<14}" for d in PROFILED_DISTRICTS) + f"{'mean lead(d)':<14}")
    for beta in BETA_SWEEP:
        row = f"{beta:<8}{v_floor_threshold(beta):<10.3f}"
        leads = []
        for d in PROFILED_DISTRICTS:
            r = results[(beta, 0.85, d)]
            fc = r["floor_crossing"]
            if fc is None:
                row += f"{'never':<14}"
            else:
                lead = (LANDFALL_DATE - fc).days
                leads.append(lead)
                row += f"{fc.strftime('%d %b')+f' ({lead}d)':<14}"
        mean_lead = np.mean(leads) if leads else float("nan")
        row += f"{mean_lead:<14.1f}"
        print(row)

    nbri_lead = (LANDFALL_DATE - NBRI_ACTIVATION_DATE).days
    print(f"\nReal NBRI activation: {NBRI_ACTIVATION_DATE} = {nbri_lead}d lead before landfall")

    # ---- Direct check of the paper's OWN literal Section 9.5 claim:
    # "For beta in [1.0, 2.0], V(t)=1 crossing dates shift by less than
    # +/-2 days." V(t)=1 is where API(t) first equals API_critical -- a
    # threshold that by construction does NOT involve beta at all (beta
    # only enters the derived p*(t) FLOOR threshold above, a different,
    # more beta-sensitive real quantity). So this check should show
    # exactly 0 days of shift across beta, which still confirms the
    # paper's claim (0 < 2), but is worth stating plainly rather than
    # silently reusing the floor-crossing analysis above as if it were
    # the same thing the paper's sentence refers to. ----
    print(f"\n{'='*100}")
    print("Direct check of the paper's own literal claim: 'V(t)=1 crossing dates shift by <2 days "
          "over beta in [1.0, 2.0]'")
    print(f"{'='*100}")
    print("V(t)=1 crossing does not involve beta at all (beta only enters the derived p*(t) floor "
          "threshold, checked separately above) -- so by construction this shift is exactly 0 days for "
          "any beta at fixed gamma. Confirmed directly, not assumed:")
    for d in PROFILED_DISTRICTS:
        crossings_by_beta = {results[(b, 0.85, d)]["v1_crossing"] for b in BETA_SWEEP}
        print(f"  {d:<15} V(t)=1 crossing at gamma=0.85, all beta in {BETA_SWEEP}: "
              f"{'SAME date for every beta -- ' + str(list(crossings_by_beta)[0]) if len(crossings_by_beta) == 1 else crossings_by_beta}")

    print(f"\nNow the real gamma_API dependence of V(t)=1 crossing (paper's other Section 9.5 claim: "
          f"'shift by 1-3 days' over gamma in [0.80, 0.90]):")
    print(f"{'district':<15}" + "".join(f"gamma={g:<12}" for g in GAMMA_SWEEP) + "max shift(d)")
    for d in PROFILED_DISTRICTS:
        dates = [results[(1.5, g, d)]["v1_crossing"] for g in GAMMA_SWEEP]
        row = f"{d:<15}" + "".join(f"{str(dt):<18}" for dt in dates)
        valid = [dt for dt in dates if dt is not None]
        max_shift = (max(valid) - min(valid)).days if len(valid) > 1 else 0
        row += f"{max_shift}"
        print(row)

    # ---- Real gamma sensitivity, at the paper's default beta=1.5 ----
    print(f"\n{'='*100}")
    print(f"Real T3/NBRI floor-crossing date by gamma_API (beta=1.5, the paper's default)")
    print(f"{'='*100}")
    print(f"{'gamma':<8}" + "".join(f"{d[:10]:<14}" for d in PROFILED_DISTRICTS) + f"{'mean lead(d)':<14}")
    for gamma in GAMMA_SWEEP:
        row = f"{gamma:<8}"
        leads = []
        for d in PROFILED_DISTRICTS:
            r = results[(1.5, gamma, d)]
            fc = r["floor_crossing"]
            if fc is None:
                row += f"{'never':<14}"
            else:
                lead = (LANDFALL_DATE - fc).days
                leads.append(lead)
                row += f"{fc.strftime('%d %b')+f' ({lead}d)':<14}"
        mean_lead = np.mean(leads) if leads else float("nan")
        row += f"{mean_lead:<14.1f}"
        print(row)

    # ---- Real robustness check against NBRI's actual date, across the
    # FULL swept grid (not just the two 1-D slices above) ----
    print(f"\n{'='*100}")
    print(f"Real robustness check: does the swept floor-crossing date (mean across the 5 real profiled "
          f"districts) stay close to NBRI's real 18 Nov activation, across the FULL beta x gamma grid?")
    print(f"{'='*100}")
    gaps = []
    for beta in BETA_SWEEP:
        for gamma in GAMMA_SWEEP:
            leads = [(LANDFALL_DATE - results[(beta, gamma, d)]["floor_crossing"]).days
                     for d in PROFILED_DISTRICTS if results[(beta, gamma, d)]["floor_crossing"] is not None]
            if not leads:
                continue
            mean_lead = np.mean(leads)
            gap_days = mean_lead - nbri_lead
            gaps.append(gap_days)
            print(f"  beta={beta:.2f} gamma={gamma:.2f}: mean floor-crossing lead={mean_lead:.1f}d "
                  f"(real NBRI={nbri_lead}d, gap={gap_days:+.1f}d)")
    print(f"\nReal gap vs NBRI's actual activation date, across the full {len(BETA_SWEEP)}x{len(GAMMA_SWEEP)} "
          f"grid: {min(gaps):+.1f}d to {max(gaps):+.1f}d (mean {np.mean(gaps):+.1f}d)")

    # ---- Real, honest flag: at the high end of the tested range (beta=2.0
    # and/or gamma=0.90), some districts' floor-crossing lands implausibly
    # early -- within or before the Oct antecedent-buildup period itself,
    # not a genuine "crossing" of a rising trajectory but V_floor(beta)
    # having dropped so low that even modest early-season rain clears it.
    # Flagged explicitly rather than silently averaged into the table
    # above (which would understate how unstable the mechanism becomes at
    # the edge of its own tested range). ----
    early_cutoff = datetime(2025, 10, 20).date()
    anomalies = [(b, g, d, r["floor_crossing"]) for (b, g, d), r in results.items()
                 if r["floor_crossing"] is not None and r["floor_crossing"] < early_cutoff]
    if anomalies:
        print(f"\nReal caveat: {len(anomalies)} (beta, gamma, district) combinations show a floor-crossing "
              f"date before {early_cutoff} -- i.e. within/before the real Oct antecedent-buildup window, "
              f"not a genuine rising-trajectory crossing:")
        for b, g, d, fc in sorted(anomalies):
            print(f"  beta={b:.2f} gamma={g:.2f} {d}: floor-crossing={fc} "
                  f"(V_floor={v_floor_threshold(b):.3f} is low enough that even early-season antecedent "
                  f"rain clears it -- the dynamic mechanism is uninformative here, always at floor)")

    # ---- Real comparison to Wada et al. 2021's published SWI approach ----
    print(f"\n{'='*100}")
    print("Real comparison to Wada et al. 2021 (paper ref [33]) -- JICA-NBRO Soil Water Index")
    print(f"{'='*100}")
    print("Real published finding: critical SWI ~= 112 (6 years of landslide records, 25 real gauging "
          "stations), regionally varying -- higher in the wetter south-west than the drier north/south.")
    print("NOT directly numerically comparable to this project's V(t): SWI is NBRO's own absolute tank-"
          "model index; V(t)=API(t)/API_critical is normalised to 1.0 at each district's own retrospective "
          "critical value (paper Section 9.2's own stated limitation vs. Wada's independently-calibrated "
          "approach).")
    print("What IS checked: does this project's own real, retrospectively-derived API_critical (17 Nov "
          "2025) vary in the SAME real direction Wada et al. report -- higher in wetter districts?")

    _, API_all = build_api_series(BLEND60_DISTRICTS_VERIFIED, gamma_api=0.85)
    api_crit_all = {d: API_all[d][REF_DATE] for d in BLEND60_DISTRICTS_VERIFIED}
    # Real Nov-2025 total rainfall per district as the wetness proxy (independent
    # of API_critical's own construction, so this isn't circular).
    nov_total = {d: sum(v for day, v in API_all[d].items() if day.month == 11) for d in BLEND60_DISTRICTS_VERIFIED}
    # (nov_total above sums API not rainfall -- corrected below using real daily P(t).)
    from compute_vt_table4 import daily_totals, DATA_DIR
    import os
    nov_daily = daily_totals(os.path.join(DATA_DIR, "era5land_ditwah_202511.nc"), BLEND60_DISTRICTS_VERIFIED)
    nov_rain_total = {d: sum(nov_daily[d].values()) for d in BLEND60_DISTRICTS_VERIFIED}

    corr = np.corrcoef([api_crit_all[d] for d in BLEND60_DISTRICTS_VERIFIED],
                        [nov_rain_total[d] for d in BLEND60_DISTRICTS_VERIFIED])[0, 1]
    print(f"\nReal Pearson correlation, API_critical vs. real Nov-2025 total rainfall, across "
          f"{len(BLEND60_DISTRICTS_VERIFIED)} verified districts: r={corr:.2f}")
    ranked = sorted(BLEND60_DISTRICTS_VERIFIED, key=lambda d: -api_crit_all[d])
    print("Top 5 by real API_critical (should skew toward known wet central-highlands/south-west if "
          "consistent with Wada et al.'s real regional pattern):")
    for d in ranked[:5]:
        print(f"  {d:<15} API_critical={api_crit_all[d]:7.1f}  Nov-2025 rain total={nov_rain_total[d]:7.1f}mm")
    print("Bottom 5:")
    for d in ranked[-5:]:
        print(f"  {d:<15} API_critical={api_crit_all[d]:7.1f}  Nov-2025 rain total={nov_rain_total[d]:7.1f}mm")

    # ---------------- figure ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for d in PROFILED_DISTRICTS:
        leads = [(LANDFALL_DATE - results[(b, 0.85, d)]["floor_crossing"]).days
                 if results[(b, 0.85, d)]["floor_crossing"] else np.nan for b in BETA_SWEEP]
        ax1.plot(BETA_SWEEP, leads, "o-", label=d)
    ax1.axhline(nbri_lead, color="black", linestyle="--", lw=1.8, label=f"Real NBRI activation ({nbri_lead}d lead)")
    ax1.axvline(1.5, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax1.set_xlabel("beta (gamma_API=0.85, paper default)")
    ax1.set_ylabel("T3/NBRI floor-crossing lead time (days before landfall)")
    ax1.set_title("Real beta sensitivity, 5 profiled districts")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    for d in PROFILED_DISTRICTS:
        leads = [(LANDFALL_DATE - results[(1.5, g, d)]["floor_crossing"]).days
                 if results[(1.5, g, d)]["floor_crossing"] else np.nan for g in GAMMA_SWEEP]
        ax2.plot(GAMMA_SWEEP, leads, "o-", label=d)
    ax2.axhline(nbri_lead, color="black", linestyle="--", lw=1.8, label=f"Real NBRI activation ({nbri_lead}d lead)")
    ax2.axvline(0.85, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax2.set_xlabel("gamma_API (beta=1.5, paper default)")
    ax2.set_ylabel("T3/NBRI floor-crossing lead time (days before landfall)")
    ax2.set_title("Real gamma_API sensitivity, 5 profiled districts")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.suptitle("Real T3/NBRI dynamic-threshold sensitivity vs. NBRI's actual documented Ditwah activation "
                  "(18 Nov 2025)", fontsize=11)
    fig.tight_layout()
    out_path = "figure_beta_gamma_sensitivity_vs_nbri.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
