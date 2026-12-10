"""
Four-category (Green/Yellow/Amber/Red) calibration comparison: CAL
(cumulative isotonic regression, extending the binary CAL already
validated in four_event_cal_vs_ens.py) vs HYB (the Dirichlet-multinomial
hybrid sketched in the paper's Section 6.2-6.3) vs raw ENS.

Real category thresholds, taken directly from the paper (Section 9.1):
T_Y = 75mm/72h (Yellow), T_A = 100mm/72h (Amber), T_R = 150mm/72h (Red).
Green is the implicit <75mm category.

Two things this script is built to actually test, not assume:

1. CAL's monotonicity-across-thresholds risk. Fitting three independent
   binary isotonic curves (one per cumulative threshold P(>=Yellow),
   P(>=Amber), P(>=Red)) on real data does not guarantee
   P_hat(>=Red) <= P_hat(>=Amber) <= P_hat(>=Yellow) for every record --
   each curve is fit separately. This is checked directly on the real
   4-event leave-one-out predictions, not assumed away.

2. HYB's exact mechanics, since the paper's own text ("Bayesian
   posterior for lower categories; raw ENS for extreme categories;
   renormalised to unity") does not specify the renormalisation formula.
   The explicit, stated convention used here: compute the full 4-category
   Dirichlet-multinomial posterior p_CS as in Section 6.2; keep p_CS's
   Amber and Red values raw-ENS instead (m_k/N_ens); redistribute the
   remaining probability mass (1 - raw_Amber - raw_Red) across
   Green/Yellow in proportion to their OWN Dirichlet-posterior ratio.
   This is a documented modelling CHOICE filling a real gap in the
   paper's spec, not a claim about what the paper's authors intended.

Climatological prior pi_0 for HYB is estimated from real pooled TRAINING
data each fold (leave-one-event-out, same discipline as CAL) -- and,
important correctness point, computed from UNIQUE (district, target)
observed outcomes, not from every (district, lead, target) record, since
the same real observed day is repeated once per lead time in the record
set and would otherwise be counted many times over in the base rate.
"""
import numpy as np

from district_grid_mapping import BLEND60_DISTRICTS, BLEND60_DISTRICTS_VERIFIED
from four_event_cal_vs_ens import (
    build_historical_event_records, HISTORICAL_EVENTS, isotonic_cal_fit_predict,
)
from ditwah_verification import build_records as build_ditwah_records
from cal_ens_verification import roc_points, auc_from_roc

T_Y, T_A, T_R = 75.0, 100.0, 150.0
CUM_THRESHOLDS = {"Yellow": T_Y, "Amber": T_A, "Red": T_R}
CATEGORY_EDGES = [T_Y, T_A, T_R]  # Green<TY<=Yellow<TA<=Amber<TR<=Red
N_ENS = 51


def _category_index(mm):
    """0=Green, 1=Yellow, 2=Amber, 3=Red."""
    if mm < T_Y:
        return 0
    if mm < T_A:
        return 1
    if mm < T_R:
        return 2
    return 3


def _member_category_counts(member_totals):
    """Returns array of length 4: [n_Green, n_Yellow, n_Amber, n_Red]."""
    idx = np.array([_category_index(m) for m in member_totals])
    return np.array([np.sum(idx == k) for k in range(4)], dtype=float)


def load_all_event_records(districts=None, verbose=True):
    if districts is None:
        districts = BLEND60_DISTRICTS_VERIFIED
    ditwah_records = build_ditwah_records(districts=districts, verbose=False)
    event_data = {"ditwah": ditwah_records}
    for ev in HISTORICAL_EVENTS:
        event_data[ev] = build_historical_event_records(ev, districts=districts, verbose=verbose)
    return event_data


def climatological_prior(records):
    """pi_0: empirical category base rate from UNIQUE (district, target)
    observed outcomes only (not repeated per lead)."""
    seen = set()
    cats = []
    for r in records:
        key = (r["district"], r["target"])
        if key in seen:
            continue
        seen.add(key)
        cats.append(_category_index(r["observed_mm"]))
    cats = np.array(cats)
    n = len(cats)
    pi0 = np.array([np.sum(cats == k) / n for k in range(4)])
    return pi0, n


def concentration(lead_days):
    d = min(lead_days, 15)
    return 20.0 + 180.0 * (d / 15.0)


def hyb_probs(member_totals, lead_days, pi0):
    """Returns (p_Green, p_Yellow, p_Amber, p_Red) under the HYB
    convention documented in the module docstring."""
    counts = _member_category_counts(member_totals)  # m_k, k=0..3
    C = concentration(lead_days)
    alpha = C * pi0
    p_cs = (alpha + counts) / (C + N_ENS)  # full Dirichlet posterior, all 4 cats

    raw = counts / N_ENS
    p_amber_raw, p_red_raw = raw[2], raw[3]
    remainder = max(1.0 - p_amber_raw - p_red_raw, 0.0)

    cs_low_sum = p_cs[0] + p_cs[1]
    if cs_low_sum > 0:
        p_green = p_cs[0] / cs_low_sum * remainder
        p_yellow = p_cs[1] / cs_low_sum * remainder
    else:
        p_green = remainder / 2
        p_yellow = remainder / 2

    return np.array([p_green, p_yellow, p_amber_raw, p_red_raw])


def fit_joint_refined_cal(train_records, test_records):
    """A genuinely joint (not just test-time-patched) alternative to
    independent per-threshold isotonic fits: after the first independent
    fit, project each TRAINING record's own fitted (Yellow, Amber, Red)
    triple onto the non-increasing cone (same PAVA projection as
    enforce_cal_monotonicity, applied to the training in-sample fitted
    values instead of test predictions), then RE-FIT a fresh isotonic
    curve per threshold against these jointly-consistent projected
    targets (continuous in [0,1], not the original binary outcome).

    This bakes cross-threshold consistency into the learned function
    itself, rather than patching it after the fact at test time -- a
    real test of whether "fit jointly" beats "fit independently, then
    project," not an assumption that it would."""
    from sklearn.isotonic import isotonic_regression, IsotonicRegression

    # Round 1: independent fits, get IN-SAMPLE training predictions.
    train_prob = {}
    train_obs = {}
    train_fitted = {}
    for name, thresh in CUM_THRESHOLDS.items():
        train_prob[name] = np.array([float(np.mean(r["member_totals"] >= thresh)) for r in train_records])
        train_obs[name] = np.array([1 if r["observed_mm"] >= thresh else 0 for r in train_records])
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        train_fitted[name] = iso.fit_transform(train_prob[name], train_obs[name])

    # Project each training record's own fitted triple onto the
    # non-increasing cone.
    triples = np.stack([train_fitted["Yellow"], train_fitted["Amber"], train_fitted["Red"]], axis=1)
    projected = np.array([isotonic_regression(row, increasing=False) for row in triples])

    # Round 2: re-fit each threshold's isotonic curve against the
    # jointly-projected continuous targets (still monotonic in x by
    # construction, but now trained toward cross-threshold consistency).
    test_prob = {name: np.array([float(np.mean(r["member_totals"] >= thresh)) for r in test_records])
                 for name, thresh in CUM_THRESHOLDS.items()}
    refined_preds = {}
    for i, name in enumerate(["Yellow", "Amber", "Red"]):
        iso2 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso2.fit(train_prob[name], projected[:, i])
        refined_preds[name] = iso2.predict(test_prob[name])
    return refined_preds


def run_comparison(districts=None, verbose=True):
    if districts is None:
        districts = BLEND60_DISTRICTS_VERIFIED
    event_data = load_all_event_records(districts=districts, verbose=verbose)
    all_events = ["ditwah"] + HISTORICAL_EVENTS

    # pooled_predictions[threshold_name] = list of dicts with event, ens, cal, hyb, observed
    pooled = {name: [] for name in CUM_THRESHOLDS}

    for held_out in all_events:
        train_events = [e for e in all_events if e != held_out]
        train_records = [r for e in train_events for r in event_data[e]]
        test_records = event_data[held_out]

        pi0, n_days = climatological_prior(train_records)
        if verbose:
            print(f"[{held_out} held out] training pi0 (Green/Yellow/Amber/Red) = "
                  f"{np.round(pi0, 3)} (from {n_days} unique training days)")

        # --- CAL: 3 independent cumulative-threshold isotonic fits ---
        cal_preds = {}
        for name, thresh in CUM_THRESHOLDS.items():
            train_prob = np.array([float(np.mean(r["member_totals"] >= thresh)) for r in train_records])
            train_obs = np.array([1 if r["observed_mm"] >= thresh else 0 for r in train_records])
            test_prob = np.array([float(np.mean(r["member_totals"] >= thresh)) for r in test_records])
            cal_preds[name] = isotonic_cal_fit_predict(train_prob, train_obs, test_prob)

        # --- CAL-joint: train-time projected refit (see docstring) ---
        cal_joint_preds = fit_joint_refined_cal(train_records, test_records)

        # --- HYB: per-record 4-category posterior, then cumulative ---
        hyb_cum = {name: [] for name in CUM_THRESHOLDS}
        for r in test_records:
            p4 = hyb_probs(r["member_totals"], r["lead"], pi0)  # Green, Yellow, Amber, Red
            hyb_cum["Yellow"].append(p4[1] + p4[2] + p4[3])
            hyb_cum["Amber"].append(p4[2] + p4[3])
            hyb_cum["Red"].append(p4[3])

        # --- raw ENS cumulative ---
        for name, thresh in CUM_THRESHOLDS.items():
            ens_prob = np.array([float(np.mean(r["member_totals"] >= thresh)) for r in test_records])
            obs = np.array([1 if r["observed_mm"] >= thresh else 0 for r in test_records])
            for i, r in enumerate(test_records):
                pooled[name].append({
                    "event": held_out, "district": r["district"], "lead": r["lead"],
                    "ens": float(ens_prob[i]), "cal": float(cal_preds[name][i]),
                    "cal_joint": float(cal_joint_preds[name][i]),
                    "hyb": float(hyb_cum[name][i]), "observed": int(obs[i]),
                })

    return pooled


def summarize(pooled_threshold, key, label):
    p = np.array([r[key] for r in pooled_threshold])
    obs = np.array([r["observed"] for r in pooled_threshold])
    brier = float(np.mean((p - obs) ** 2))
    roc = roc_points(p, obs)
    auc = auc_from_roc(roc["POFD"], roc["POD"])
    warn = p > 0.5
    hits = np.sum(warn & (obs == 1)); misses = np.sum((~warn) & (obs == 1))
    fa = np.sum(warn & (obs == 0))
    pod = hits / (hits + misses) if (hits + misses) > 0 else float("nan")
    far = fa / (fa + hits) if (fa + hits) > 0 else float("nan")
    print(f"  {label:<10} n={len(p):5d}  obs_rate={obs.mean():.3f}  Brier={brier:.4f}  "
          f"AUC={auc:.3f}  POD={pod:.3f}  FAR={far:.3f}")


def enforce_cal_monotonicity(pooled):
    """L2-optimal projection of each record's (P_Yellow, P_Amber, P_Red)
    triple onto the non-increasing cone, via pool-adjacent-violators
    (sklearn.isotonic.isotonic_regression). This is the minimum-distortion
    fix for the independent-fit crossing problem: for each record it finds
    the closest (in squared error) non-increasing triple to the three
    independently-fit CAL predictions, rather than an ad hoc sequential
    clip (which is order-dependent and not variance-optimal). Adds a
    "cal_mono" key to every record dict in place and returns pooled."""
    from sklearn.isotonic import isotonic_regression

    n = len(pooled["Yellow"])
    y = np.array([r["cal"] for r in pooled["Yellow"]])
    a = np.array([r["cal"] for r in pooled["Amber"]])
    red = np.array([r["cal"] for r in pooled["Red"]])

    triples = np.stack([y, a, red], axis=1)  # (n, 3)
    projected = np.array([isotonic_regression(row, increasing=False) for row in triples])

    for i in range(n):
        pooled["Yellow"][i]["cal_mono"] = float(projected[i, 0])
        pooled["Amber"][i]["cal_mono"] = float(projected[i, 1])
        pooled["Red"][i]["cal_mono"] = float(projected[i, 2])
    return pooled


def check_cal_monotonicity(pooled, key="cal"):
    """Real check: does cumulative CAL preserve P(>=Yellow) >= P(>=Amber)
    >= P(>=Red) record-by-record? Not assumed -- counted directly."""
    # index records identically across the three threshold pools (same
    # order: for-loop over all_events then test_records, deterministic)
    y = np.array([r[key] for r in pooled["Yellow"]])
    a = np.array([r[key] for r in pooled["Amber"]])
    red = np.array([r[key] for r in pooled["Red"]])
    n = len(y)
    viol_ya = np.sum(y < a - 1e-9)
    viol_ar = np.sum(a < red - 1e-9)
    print(f"\nCAL[{key}] monotonicity check (n={n} records):")
    print(f"  P(>=Yellow) < P(>=Amber) violations: {viol_ya} ({100*viol_ya/n:.2f}%)")
    print(f"  P(>=Amber)  < P(>=Red)   violations: {viol_ar} ({100*viol_ar/n:.2f}%)")


if __name__ == "__main__":
    pooled = run_comparison(verbose=True)

    print("\n--- Before monotonicity projection ---")
    for name in ["Yellow", "Amber", "Red"]:
        print(f"\n=== Cumulative threshold: {name} ===")
        summarize(pooled[name], "ens", "ENS")
        summarize(pooled[name], "cal", "CAL")
    check_cal_monotonicity(pooled, key="cal")

    enforce_cal_monotonicity(pooled)
    print("\n\n--- After test-time monotonicity projection (CAL-mono) ---")
    for name in ["Yellow", "Amber", "Red"]:
        print(f"\n=== Cumulative threshold: {name} ===")
        summarize(pooled[name], "ens", "ENS")
        summarize(pooled[name], "cal", "CAL (unconstrained)")
        summarize(pooled[name], "cal_mono", "CAL-mono (test-time projected)")
        summarize(pooled[name], "cal_joint", "CAL-joint (train-time refit)")
    check_cal_monotonicity(pooled, key="cal_mono")
    check_cal_monotonicity(pooled, key="cal_joint")
