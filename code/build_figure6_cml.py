"""
Rebuild Figure 6: ERA5-Land-derived vs CML+NBRI-derived V(t) and p*(t) for
Ratnapura and Kegalle, November 2025, using the CORRECT API_critical
definition (Section 4.5: each district's own API on 17 November 2025),
replacing the previous version that used an unspecified "ERA5 P95
climatology" API_critical and reported an implausible ~3-8x immediate
saturation under CML input. No source script for the previous image
existed in this project (confirmed by search).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import date, timedelta

from compute_vt_table4 import daily_totals, GAMMA_API
from ditwah_data_ingestion import load_blend60_hourly_series

DISTRICTS = ["Ratnapura", "Kegalle"]
DATA_DIR = "/sessions/confident-vigilant-cray/mnt/Bayesian Decision Theory/Data/era5land_9events"
REF_DATE = date(2025, 11, 17)
LANDFALL = date(2025, 11, 27)
BETA, P_BASE, FLOOR = 1.5, 0.10, 0.05  # corrected floor: p_timely ~= 0.05 (Section 4.4)


def p_star(v):
    return max(P_BASE / (1 + BETA * v * (1 - P_BASE)), FLOOR)


def build_series():
    oct_daily = daily_totals(f"{DATA_DIR}/era5land_ditwah_oct_202510.nc", DISTRICTS)
    nov_era5_daily = daily_totals(f"{DATA_DIR}/era5land_ditwah_202511.nc", DISTRICTS)

    blend_times, blend_series = load_blend60_hourly_series(districts=DISTRICTS)
    blend_daily = {d: {} for d in DISTRICTS}
    for i, t in enumerate(blend_times):
        day = (t - timedelta(hours=1)).date()
        for d in DISTRICTS:
            blend_daily[d][day] = blend_daily[d].get(day, 0.0) + blend_series[d][i]

    out = {}
    for d in DISTRICTS:
        days_era5 = sorted(set(oct_daily[d]) | set(nov_era5_daily[d]))
        P_era5 = {**oct_daily[d], **nov_era5_daily[d]}
        api_era5 = {}
        prev = 0.0
        for day in days_era5:
            api_era5[day] = P_era5.get(day, 0.0) + GAMMA_API * prev
            prev = api_era5[day]
        api_critical = api_era5[REF_DATE]

        days_cml = sorted(set(oct_daily[d]) | set(blend_daily[d]))
        P_cml = {**oct_daily[d], **blend_daily[d]}
        api_cml = {}
        prev = 0.0
        for day in days_cml:
            api_cml[day] = P_cml.get(day, 0.0) + GAMMA_API * prev
            prev = api_cml[day]

        out[d] = dict(P_era5=P_era5, api_era5=api_era5, P_cml=P_cml, api_cml=api_cml,
                       api_critical=api_critical, days_era5=days_era5, days_cml=days_cml)
    return out


def main():
    data = build_series()
    plot_start, plot_end = date(2025, 11, 1), date(2025, 12, 1)

    fig, axes = plt.subplots(3, 2, figsize=(15, 12))

    for col, d in enumerate(DISTRICTS):
        dd = data[d]
        days = [x for x in dd["days_era5"] if plot_start <= x <= plot_end]
        days_cml_plot = [x for x in dd["days_cml"] if plot_start <= x <= plot_end]

        # (a)/(d) daily rainfall
        ax = axes[0, col]
        ax2 = ax.twinx()
        p_era5 = [dd["P_era5"].get(x, 0.0) for x in days]
        p_cml = [dd["P_cml"].get(x, 0.0) for x in days_cml_plot]
        ax.bar(days, p_era5, color="steelblue", alpha=0.8, label="ERA5-Land")
        ax2.plot(days_cml_plot, p_cml, color="firebrick", marker="o", markersize=3, label="CML blend60")
        ax.axvline(LANDFALL, color="darkred", linestyle="--", linewidth=1.3)
        ax.set_title(f"({'a' if col==0 else 'd'}) {d} — daily rainfall P(t)")
        ax.set_ylabel("ERA5-Land rainfall (mm/day)", color="steelblue")
        ax2.set_ylabel("CML rainfall (mm/day)", color="firebrick")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)

        # (b)/(e) API
        ax = axes[1, col]
        api_era5_vals = [dd["api_era5"][x] for x in days]
        api_cml_vals = [dd["api_cml"][x] for x in days_cml_plot]
        ax.fill_between(days, api_era5_vals, color="steelblue", alpha=0.4, label="ERA5-Land API(t)")
        ax.fill_between(days_cml_plot, api_cml_vals, color="firebrick", alpha=0.3, label="CML API(t)")
        ax.axhline(dd["api_critical"], color="grey", linestyle=":", linewidth=1.3,
                   label="API$_{critical}$ (17 Nov, ERA5-Land)")
        ax.axvline(LANDFALL, color="darkred", linestyle="--", linewidth=1.3)
        ax.set_title(f"({'b' if col==0 else 'e'}) {d} — Antecedent Precipitation Index")
        ax.set_ylabel("API (mm)")
        ax.legend(loc="upper left", fontsize=8)

        # (c)/(f) V(t) and p*(t)
        ax = axes[2, col]
        ac = dd["api_critical"]
        v_era5 = [dd["api_era5"][x] / ac for x in days]
        v_cml = [dd["api_cml"][x] / ac for x in days_cml_plot]
        ax.plot(days, v_era5, color="steelblue", linewidth=2, label="ERA5-Land V(t)")
        ax.plot(days_cml_plot, v_cml, color="firebrick", linewidth=2, label="CML+NBRI V(t)")
        ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.1, label="V = 1")
        ax.axvline(LANDFALL, color="darkred", linestyle="--", linewidth=1.3)
        ax2 = ax.twinx()
        pstar_era5 = [p_star(v) * 100 for v in v_era5]
        pstar_cml = [p_star(v) * 100 for v in v_cml]
        ax2.plot(days, pstar_era5, color="steelblue", linestyle=":", linewidth=1.3)
        ax2.plot(days_cml_plot, pstar_cml, color="firebrick", linestyle=":", linewidth=1.3)
        ax2.axhline(FLOOR * 100, color="grey", linestyle=":", linewidth=1, alpha=0.6)
        ax2.text(days[0], FLOOR * 100 + 0.15, "floor 5%", fontsize=7, color="grey")
        ax.set_title(f"({'c' if col==0 else 'f'}) {d} — V(t) and p*(t)")
        ax.set_ylabel("V(t)")
        ax2.set_ylabel("p*(t) slope failure (%)")
        ax.legend(loc="upper left", fontsize=8)

        for ax_ in (axes[0, col], axes[1, col], axes[2, col]):
            ax_.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            ax_.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))

    plt.tight_layout()
    out_path = "figure6_cml_vs_era5.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

    # Print the real numbers used in the text, for verification
    for d in DISTRICTS:
        dd = data[d]
        ac = dd["api_critical"]
        v_era5_lf = dd["api_era5"][LANDFALL] / ac
        v_cml_lf = dd["api_cml"][LANDFALL] / ac
        print(f"{d}: API_critical={ac:.1f}, V_era5(landfall)={v_era5_lf:.2f}, V_cml(landfall)={v_cml_lf:.2f}")


if __name__ == "__main__":
    main()
