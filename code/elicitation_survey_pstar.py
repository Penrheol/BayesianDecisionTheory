"""
Real primary elicitation data: David's own direct interviews with Sri
Lankan sector focal points (2026-07-23 upload: "Private Sector Survey on
Tropical Cyclone Early Warning Decision Making.xlsx"; extended 2026-07-25
by a new upload from Trent Hemachandra, CCC survey lead, adding 5 more
respondents -- 3 Construction, 2 Transport and Logistics -- to the
original 7). Unlike the CCC firm survey (Section 3.4, n=76, demand-
assessment style -- no direct cost/loss elicitation), these 12 responses
(4 Agriculture, 3 Tourism, 3 Construction, 2 Transport and Logistics)
directly answer the five-step protocol's Step 1 (cost of protective
action), Step 2 (loss under inaction), and Step 4 (required lead time)
questions, with a named real decision-maker role per response (CEO,
Managing Director, Sector Director, Tour Manager, General Manager,
Health & Safety Officer, Project Manager, Area Manager, Logistics
Manager).

This is the first REAL direct elicitation-protocol data collected for
this paper -- previously (v92) Section 7.1 explicitly flagged that no
such fieldwork had been conducted. Computes the binary cost-loss
p* = c/(c+l) wherever cost and loss are both quantified (or bounded) in
the source; where either is only qualitatively described ("difficult to
estimate"/"depends on damage"), no p* is computed -- reported as a real,
honest gap, not guessed or interpolated.

Source data transcribed directly from the uploaded spreadsheets, one row
per respondent. Run this file directly to reproduce every number cited
in Section 7.1 / Table 3 for Agriculture, Tourism, Construction, and
Transport and Logistics.
"""

RESPONSES = [
    {
        "sector": "Agriculture", "role": "CEO",
        "cost": 50, "cost_note": "Approx Rs. 50m",
        "loss": 500, "loss_is_lower_bound": True,
        "loss_note": "More than Rs. 500m (lower bound only)",
        "lead_time_days": 14, "lead_note": "Min 2 weeks",
    },
    {
        "sector": "Agriculture", "role": "Managing Director",
        "cost": 18, "cost_note": "Approx. Rs. 18 million",
        "loss": 220, "loss_is_lower_bound": False,
        "loss_note": "Approx. Rs. 220 million",
        "lead_time_days": 30, "lead_note": "One month",
    },
    {
        "sector": "Agriculture", "role": "CEO",
        "cost": 22, "cost_note": "Approx. Rs. 22 million",
        "loss": 180, "loss_is_lower_bound": False,
        "loss_note": "Approx. Rs. 180 million",
        "lead_time_days": 30, "lead_note": "One month",
    },
    {
        "sector": "Tourism", "role": "Tour manager",
        "cost": None, "cost_note": "Difficult to estimate",
        "loss": None, "loss_note": "Difficult to estimate",
        "lead_time_days": 2.5, "lead_note": "2-3 days",
    },
    {
        "sector": "Agriculture", "role": "Director in Charge of Agriculture",
        "cost_pct": 40, "cost_note": "40% of total revenue",
        "loss_pct_range": (60, 100), "loss_note": "60-100% of total revenue",
        "lead_time_days": 45, "lead_note": "One and a half months",
    },
    {
        "sector": "Tourism", "role": "Tour manager / CEO",
        "cost": None,
        "cost_note": "Difficult to estimate (rescheduling, insurance, cancellations)",
        "loss": None,
        "loss_note": "Difficult to estimate (needs govt evacuation + 24h hotline)",
        "lead_time_days": 1, "lead_note": "24 hours",
    },
    {
        "sector": "Tourism", "role": "General manager / operations director",
        "cost": None, "cost_note": "15-25% more of total client payment",
        "loss": None,
        "loss_note": "Difficult to quantify (trust/reputation/life)",
        "lead_time_days": 3, "lead_note": "3 days",
    },
    {
        "sector": "Construction", "role": "Health & safety officer / Project manager",
        "cost": 0.2, "cost_note": "Approx. Rs. 200,000",
        "loss": 1, "loss_is_lower_bound": True,
        "loss_note": "More than Rs. 1 million (lower bound only; most covered by insurance)",
        "lead_time_days": 1.5, "lead_note": "1-2 days",
    },
    {
        "sector": "Construction", "role": "Area manager",
        "cost": 0.1, "cost_note": "Approx. Rs. 100,000",
        "loss": None, "loss_note": "Depends on damage to machinery",
        "lead_time_days": 2, "lead_note": "2 days",
    },
    {
        "sector": "Construction", "role": "Project manager",
        "cost": 0.5, "cost_note": "Approx. Rs. 500,000",
        "loss": None, "loss_note": "Depends on damage to machinery",
        "lead_time_days": 5, "lead_note": "5 days",
    },
    {
        "sector": "Transport and Logistics", "role": "CEO",
        "cost": 0.2, "cost_note": "Rs. 200,000",
        "loss": 5, "loss_is_lower_bound": False,
        "loss_note": "Rs. 5 million (depends on vehicle damage; most covered by insurance)",
        "lead_time_days": 1.5, "lead_note": "1-2 days",
    },
    {
        "sector": "Transport and Logistics", "role": "Logistics manager",
        "cost": 0.1, "cost_note": "Rs. 100,000",
        "loss": 1, "loss_is_lower_bound": True,
        "loss_note": "North of Rs. 1 million (lower bound only)",
        "lead_time_days": 1, "lead_note": "1 day",
    },
]


def pstar(c, l):
    return c / (c + l)


def main():
    print(f"{'Sector':<24}{'Role':<38}{'p*':>18}  detail")
    by_sector_points = {}   # sector -> [fully quantified point p*]
    by_sector_bounds = {}   # sector -> [lower-bound-only p*]
    ag_pct_range = None
    for r in RESPONSES:
        sector, role = r["sector"], r["role"]
        if "cost_pct" in r:
            c = r["cost_pct"]
            lo, hi = r["loss_pct_range"]
            p_using_hi_loss = pstar(c, hi)   # larger loss -> smaller p*
            p_using_lo_loss = pstar(c, lo)   # smaller loss -> larger p*
            ag_pct_range = (p_using_hi_loss, p_using_lo_loss)
            print(f"{sector:<24}{role:<38}{p_using_hi_loss:.3f}-{p_using_lo_loss:.3f}   "
                  f"{r['cost_note']} / {r['loss_note']}")
        elif r["cost"] is not None and r["loss"] is not None:
            c, l = r["cost"], r["loss"]
            p = pstar(c, l)
            if r.get("loss_is_lower_bound"):
                by_sector_bounds.setdefault(sector, []).append(p)
                print(f"{sector:<24}{role:<38}{'<= ' + format(p, '.3f'):>18}   "
                      f"c=Rs.{c}m, l>Rs.{l}m")
            else:
                by_sector_points.setdefault(sector, []).append(p)
                print(f"{sector:<24}{role:<38}{p:>18.3f}   c=Rs.{c}m, l=Rs.{l}m")
        else:
            print(f"{sector:<24}{role:<38}{'n/a':>18}   cost/loss not quantifiable "
                  f"-- {r['cost_note']}")

    print()
    ag_points = by_sector_points.get("Agriculture", [])
    ag_bounds = by_sector_bounds.get("Agriculture", [])
    all_vals = ag_points + ag_bounds + list(ag_pct_range)
    print(f"Agriculture (n=4 respondents): p* range across all real figures = "
          f"{min(all_vals):.3f}-{max(all_vals):.3f}")
    print(f"  Exact (non-bounded) Rs.-figure respondents (n={len(ag_points)}): "
          f"{[round(p,3) for p in ag_points]}, mean={sum(ag_points)/len(ag_points):.3f}")
    print(f"  Lower-bound-only respondent (n=1): p* <= {ag_bounds[0]:.3f} "
          f"(consistent with the above, since real loss exceeds the reported floor)")
    print(f"  Revenue-share respondent (n=1): p* = {ag_pct_range[0]:.3f}-{ag_pct_range[1]:.3f} "
          f"(across the reported 60-100% loss range)")
    ag_leads = [r["lead_time_days"] for r in RESPONSES if r["sector"] == "Agriculture"]
    print(f"  Required lead times reported: {ag_leads} days")

    print()
    tourism_leads = [r["lead_time_days"] for r in RESPONSES if r["sector"] == "Tourism"]
    print(f"Tourism (n=3 respondents): cost/loss not quantifiable in any response "
          f"(all 'difficult to estimate/quantify').")
    print(f"  Required lead times reported: {tourism_leads} days (real, all respondents)")

    print()
    con_points = by_sector_points.get("Construction", [])
    con_bounds = by_sector_bounds.get("Construction", [])
    con_leads = [r["lead_time_days"] for r in RESPONSES if r["sector"] == "Construction"]
    print(f"Construction (n=3 respondents, added 2026-07-25): cost/loss jointly "
          f"quantifiable in 1 of 3 (other 2: loss only described as 'depends on "
          f"damage to machinery').")
    if con_bounds:
        print(f"  Lower-bound-only respondent (n={len(con_bounds)}): "
              f"p* <= {con_bounds[0]:.3f} (health & safety officer / project manager)")
    print(f"  Required lead times reported: {con_leads} days (real, all respondents)")

    print()
    tr_points = by_sector_points.get("Transport and Logistics", [])
    tr_bounds = by_sector_bounds.get("Transport and Logistics", [])
    tr_leads = [r["lead_time_days"] for r in RESPONSES if r["sector"] == "Transport and Logistics"]
    tr_vals = tr_points + tr_bounds
    print(f"Transport and Logistics (n=2 respondents, added 2026-07-25): cost/loss "
          f"jointly quantifiable in both responses.")
    print(f"  Point estimate (n={len(tr_points)}): {[round(p,3) for p in tr_points]} (CEO)")
    if tr_bounds:
        print(f"  Lower-bound-only (n={len(tr_bounds)}): p* <= {tr_bounds[0]:.3f} "
              f"(logistics manager)")
    print(f"  Combined real p* range: {min(tr_vals):.3f}-{max(tr_vals):.3f}")
    print(f"  Required lead times reported: {tr_leads} days (real, all respondents)")


if __name__ == "__main__":
    main()
