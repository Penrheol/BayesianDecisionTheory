import numpy as np

# ============================================================
# Full rebuild of Table 1 (Section 3.3.1): mismatch rate and
# mean regret between the single-threshold decision rule and
# the true Bayes-optimal argmin, across all three loss-function
# classes in the paper's own taxonomy (Section 3.3):
#   - Piecewise-linear (gamma_c=gamma_l=1)
#   - Power-law convex (gamma_c=1, gamma_l=2.25 on the miss side)
#   - LINEX (a=1.5 on the miss side; linear false-alarm side)
#
# Extends verify_threshold_reduction.py, which only covered the
# piecewise-linear and power-law classes' mismatch rate and never
# computed LINEX, regret, or the worked numerical example.
# ============================================================

K = 4
c, l = 1.0, 9.0  # l/c = 9, matches paper's disaster-mgmt p*_base = 0.10
P_STAR = c / (c + l)
CATS = ["Green", "Yellow", "Amber", "Red"]


def loss_matrix_powerlaw(gamma_c, gamma_l, c=c, l=l):
    L = np.zeros((K, K))
    for W in range(1, K + 1):
        for x in range(1, K + 1):
            if W > x:
                L[W - 1, x - 1] = c * abs(W - x) ** gamma_c
            elif W < x:
                L[W - 1, x - 1] = l * abs(W - x) ** gamma_l
    return L


def loss_matrix_linex(a, c=c, l=l):
    L = np.zeros((K, K))
    denom = np.exp(a) - a - 1
    for W in range(1, K + 1):
        for x in range(1, K + 1):
            if W > x:
                L[W - 1, x - 1] = c * abs(W - x)  # false-alarm side stays linear
            elif W < x:
                d = abs(W - x)
                L[W - 1, x - 1] = l * (np.exp(a * d) - a * d - 1) / denom
    return L


def argmin_W(L, p):
    EL = L @ p
    w = int(np.argmin(EL))
    return w + 1, EL


def exceedance_rule(p, p_star=P_STAR):
    W = 1
    for k in range(2, K + 1):
        p_exceed = sum(p[k - 1:])
        if p_exceed > p_star:
            W = k
    return W


CLASSES = {
    "Piecewise-linear (gamma=1)": loss_matrix_powerlaw(1, 1),
    "Power-law convex (gamma_l=2.25)": loss_matrix_powerlaw(1, 2.25),
    "LINEX (a=1.5)": loss_matrix_linex(1.5),
}

n_trials = 20000
rng = np.random.default_rng(0)
draws = rng.dirichlet(np.ones(K), size=n_trials)

print(f"{'Class':<32}{'Mismatch %':<12}{'Mean regret':<14}{'Regret % of l':<14}")
for label, L in CLASSES.items():
    mismatches = 0
    regrets = []
    for p in draws:
        w_argmin, EL = argmin_W(L, p)
        w_rule = exceedance_rule(p)
        if w_argmin != w_rule:
            mismatches += 1
            regret = EL[w_rule - 1] - EL[w_argmin - 1]
            regrets.append(regret)
    mismatch_pct = 100 * mismatches / n_trials
    mean_regret = np.mean(regrets) if regrets else 0.0
    mean_regret_pct_l = 100 * mean_regret / l
    print(f"{label:<32}{mismatch_pct:<12.1f}{mean_regret:<14.3f}{mean_regret_pct_l:<14.1f}")

print()
print("--- Worked example: p = (0.904, 0.085, 0.010, 0.001) ---")
p_ex = np.array([0.904, 0.085, 0.010, 0.001])
for k in range(1, K + 1):
    p_exceed = sum(p_ex[k - 1:])
    print(f"  P(X>={CATS[k-1]}) = {p_exceed:.3f}")
w_rule_ex = exceedance_rule(p_ex)
print(f"  Single-threshold rule issues: {CATS[w_rule_ex-1]}")

for label, L in CLASSES.items():
    w_argmin_ex, EL = argmin_W(L, p_ex)
    print(f"  {label}: argmin = {CATS[w_argmin_ex-1]}  "
          f"E[L|Green]={EL[0]:.3f}  E[L|Yellow]={EL[1]:.3f}  "
          f"(regret if rule=Green, true=argmin: {EL[w_rule_ex-1]-EL[w_argmin_ex-1]:.3f})")
