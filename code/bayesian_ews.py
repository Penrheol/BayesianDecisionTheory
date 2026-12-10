"""
Bayesian Decision Theory for Issuing Natural Hazard Warnings
============================================================

Implementation based on:
Economou T, Stephenson DB, Rougier JC, Neal RA, Mylne KR (2016)
"On the use of Bayesian decision theory for issuing natural hazard warnings"
Proc. R. Soc. A 472: 20160295

This module implements:
  - Three probability models for p(x|y): CLIM, CAL, ENS
  - Parametric loss functions for end-users and forecasters
  - The Bayes decision rule (optimal warning selection)
  - The Met Office MOrule (heuristic baseline)
  - Brier score verification with bootstrap confidence intervals
  - Reliability diagram construction
  - Cumulative loss tracking over an evaluation period

Real published data
--------------------
The paper's electronic supplementary material (figshare, DOI
10.6084/m9.figshare.4038066) contains real numbers used in the paper:
  - Table 3's forecast/observation contingency table for the n=324
    estimation period (winter 2012-2013), reproduced in
    `table3_contingency.csv`.
  - The fitted CAL model p(x|y) for each modal label y=1..8, used for
    Figure 3, reproduced in `pprob_calibration_by_modal_label.csv`.
  - The real 278-point evaluation period (winter 2013-2014): observed
    states x(t) and the CLIM/CAL/ENS/PERF probability forecasts
    theta(t) actually used to produce Figures 4-7 and Table 6,
    reproduced in `evaluation_period_2013_2014.csv`.
See `load_real_evaluation_data` and `load_table3_contingency` below.
`generate_synthetic_data` (Section 8) remains available as a stand-in
for exploratory testing, but the real data above should be preferred
wherever ground-truth validation against the paper is needed.
"""

import csv
import os
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# =============================================================================
# Section 1: Data Structures
# =============================================================================

# Warning levels (action space A) and state-of-nature categories (state space X)
WARNING_LABELS = {1: "green", 2: "yellow", 3: "amber", 4: "red"}
STATE_LABELS = {1: "very low", 2: "low", 3: "medium", 4: "high"}

# Precipitation thresholds (mm) for observed weather categories
OBS_THRESHOLDS = [0, 18, 25, 30]  # boundaries for x = 1,2,3,4

# Ensemble forecast category thresholds (mm) for 8-category z
FORECAST_THRESHOLDS = [0, 5, 10, 15, 18, 20, 25, 30]


def _modal_label_with_tiebreak(z: np.ndarray) -> int:
    """Modal label y in {1,...,8} for a single forecast vector z, with the
    tie-breaking rule from Section 4c(ii): 'in case of tied values, y is
    chosen as the label closest to the second-most-represented label.'

    Add-one smoothing (z' = z + 1) does not change which categories tie for
    the maximum, so ties are detected directly on z.

    Interpretation: find all categories tied for the mode. Among the
    remaining categories, find the second-most-represented label (the mode
    of what's left after removing the tied max categories). The returned
    label is whichever of the tied maxima is numerically closest to that
    second-most-represented label (ties in distance broken by the smaller
    label, i.e. the lower/more cautious category).
    """
    z = np.asarray(z)
    max_val = z.max()
    tied = np.flatnonzero(z == max_val)  # 0-indexed candidate categories
    if len(tied) == 1:
        return int(tied[0]) + 1

    remaining_mask = np.ones(len(z), dtype=bool)
    remaining_mask[tied] = False
    if not remaining_mask.any():
        # Degenerate case: every category tied (e.g. all zeros) -> no
        # meaningful "second" label; fall back to first tied candidate.
        return int(tied[0]) + 1

    second_label = int(np.argmax(np.where(remaining_mask, z, -np.inf)))
    distances = np.abs(tied - second_label)
    best = tied[np.argmin(distances)]
    return int(best) + 1


@dataclass
class EnsembleData:
    """Container for paired observation/forecast data.

    Attributes:
        observations: Array of observed state-of-nature categories x in {1,2,3,4}
        forecasts_z: Array of shape (n, 8) with ensemble member counts in each
                     of the 8 forecast categories.
        m: Number of ensemble members (default 51 for ECMWF).
    """
    observations: np.ndarray      # shape (n,), values in {1,2,3,4}
    forecasts_z: np.ndarray       # shape (n, 8), counts per forecast category
    m: int = 51

    @property
    def n(self):
        return len(self.observations)

    @property
    def modal_labels(self):
        """Compute modal forecast label y in {1,...,8} using add-one smoothing.

        Per Section 4c(ii): y is the modal label of z', where z' applies
        add-one smoothing: z'_k = (z_k + 1) for k=1,...,8 and the new
        frequency is z'/(m+8). y is chosen as the label closest to the
        second-most-represented label in case of ties.

        Note: adding a constant (+1) to every category does not change
        which categories are tied for the max, so z and z' have the same
        set of argmax candidates; tie-breaking is handled explicitly by
        _modal_label_with_tiebreak below.
        """
        z = self.forecasts_z
        n = z.shape[0]
        y = np.zeros(n, dtype=int)
        for t in range(n):
            y[t] = _modal_label_with_tiebreak(z[t])
        return y


# =============================================================================
# Section 2: Probability Models for p(x | y) — Equations 4.1–4.4
# =============================================================================

class ModelCLIM:
    """Climatological model — Eq. 4.1.

    Uses only the marginal frequency p(x) = n_j / n, ignoring forecasts.
    Provides a baseline that any useful forecast model should beat.
    """

    def __init__(self):
        self.p_x = None  # marginal probabilities p(x=j) for j=1,...,4

    def fit(self, data: EnsembleData):
        """Estimate p(x) from the estimation period."""
        counts = np.array([np.sum(data.observations == j) for j in range(1, 5)])
        self.p_x = counts / data.n
        return self

    def predict(self, y: Optional[int] = None) -> np.ndarray:
        """Return p(x|y) = p(x), independent of forecast y."""
        return self.p_x.copy()

    def update(self, x_new: int, y_new: Optional[int] = None):
        """Sequentially update marginal frequencies (online learning)."""
        # Not implemented for simplicity; in practice one would
        # maintain running counts.
        pass


class ModelCAL:
    """Calibration model — Eqs. 4.2–4.3.

    Uses Bayes' theorem to compute p(x|y) from:
      - p(y|x): estimated with add-one smoothing (Eq. 4.2)
      - p(x): marginal climatological frequencies (Eq. 4.1)

    This 'calibrates' the raw ensemble forecasts against historical
    observation–forecast pairs.
    """

    def __init__(self):
        self.contingency = None  # n_{k,j} table: shape (8, 4)
        self.p_x = None

    def fit(self, data: EnsembleData):
        """Build the contingency table (Table 3) from estimation data."""
        y = data.modal_labels
        self.contingency = np.zeros((8, 4))
        for k in range(1, 9):
            for j in range(1, 5):
                self.contingency[k - 1, j - 1] = np.sum(
                    (y == k) & (data.observations == j)
                )
        # Marginal p(x)
        counts = np.array([np.sum(data.observations == j) for j in range(1, 5)])
        self.p_x = counts / data.n
        return self

    def predict(self, y: int) -> np.ndarray:
        """Compute p(x=j | y=k) using Bayes' theorem (Eq. 4.3).

        p(x=j | y=k) = p(y=k | x=j) * p(x=j) / sum_j'[p(y=k|x=j')*p(x=j')]

        where p(y=k|x=j) uses add-one smoothing (Eq. 4.2).
        """
        k = y - 1  # 0-indexed forecast category
        # p(y=k | x=j) with add-one smoothing
        p_y_given_x = np.array([
            (self.contingency[k, j] + 1) / (np.sum(self.contingency[:, j]) + 8)
            for j in range(4)
        ])
        numerator = p_y_given_x * self.p_x
        denominator = np.sum(numerator)
        if denominator == 0:
            return np.ones(4) / 4
        return numerator / denominator


class ModelENS:
    """Raw ensemble model — Eq. 4.4.

    Directly uses ensemble member frequencies as probabilities,
    assuming the ensemble is a perfect representation of uncertainty.
    This is the model implicitly used by the Met Office first-guess tool.
    """

    def __init__(self, m: int = 51):
        self.m = m

    def fit(self, data: EnsembleData):
        """No fitting needed — uses raw ensemble frequencies."""
        self.m = data.m
        return self

    def predict_from_z(self, z: np.ndarray) -> np.ndarray:
        """Compute p(x|z) directly from the 8-category ensemble counts.

        p(x=1|z) = sum_{k=1}^{4} z_k / m
        p(x=2|z) = sum_{k=5}^{6} z_k / m
        p(x=3|z) = z_7 / m
        p(x=4|z) = z_8 / m
        """
        p = np.zeros(4)
        p[0] = np.sum(z[0:4]) / self.m    # categories 1-4 → very low
        p[1] = np.sum(z[4:6]) / self.m    # categories 5-6 → low
        p[2] = z[6] / self.m              # category 7 → medium
        p[3] = z[7] / self.m              # category 8 → high
        return p


class ModelPERF:
    """Perfect knowledge model — knows the true state of nature.

    Used as a lower bound on achievable loss; provides p(x|y) as a
    point mass on the true observed x.
    """

    def predict(self, x_true: int) -> np.ndarray:
        p = np.zeros(4)
        p[x_true - 1] = 1.0
        return p


# =============================================================================
# Section 3: Loss Functions — Eq. 4.6–4.7 and Tables 4–5
# =============================================================================

@dataclass
class LossParameters:
    """Parameters for the power-law loss function (Eq. 4.7).

    L(a, x) = C(a) + LR(a) * D(x)

    where:
        C(a)  = c * a^{gamma_c}           (protection cost, increasing in a)
        LR(a) = l * (1 - a^{gamma_l})     (loss reduction, decreasing in a)
        D(x)  = x^{gamma_d}               (damage intensity, increasing in x)

    For discrete warnings (I levels) and states (J levels):
        a_i = (i-1)/(I-1),  x_j = (j-1)/(J-1)

    Parameters:
        c: Maximum prevention/protection cost
        l: Maximum damage loss
        gamma_c: Shape parameter for protection cost (>0)
        gamma_l: Shape parameter for loss reduction (>0)
        gamma_d: Shape parameter for damage intensity (>0)
    """
    c: float = 25.0
    l: float = 100.0
    gamma_c: float = 1.74
    gamma_l: float = 0.60
    gamma_d: float = 0.32
    I: int = 4   # number of warning levels
    J: int = 4   # number of states of nature


def compute_loss_matrix(params: LossParameters) -> np.ndarray:
    """Construct the I x J loss matrix L(a_i, x_j) per Eq. 4.6–4.7.

    Returns the exact continuous-valued loss matrix (float), matching
    Eq. 4.6-4.7 precisely. This matters for correctness: feeding a
    rounded-to-integer loss matrix into `bayes_rule` can flip the argmin
    in close calls. Verified case: with the paper's real fitted CAL model
    p(x|y=3) = (0.613, 0.203, 0.071, 0.113) and the parameters below,
    the exact loss matrix gives expected loss 19.05 (yellow) vs 19.21
    (amber) -> yellow wins, matching Table 6. Rounding L to integers first
    flips this to 19.08 (amber) vs 19.31 (yellow) -> wrong answer.
    Use `np.round(...)` only when *displaying* the matrix (see
    `print_loss_table`), never before passing it to a decision rule.

    Returns:
        L: array of shape (I, J), dtype float, where L[i, j] is the loss
           when warning level i+1 is issued and state j+1 occurs.
    """
    I, J = params.I, params.J
    L = np.zeros((I, J))

    for i in range(I):
        a = i / (I - 1) if I > 1 else 0   # continuous action a_i
        for j in range(J):
            x = j / (J - 1) if J > 1 else 0  # continuous state x_j

            # Protection cost: C(a) = c * a^gamma_c
            C_a = params.c * (a ** params.gamma_c) if a > 0 else 0

            # Loss reduction: LR(a) = l * (1 - a^gamma_l)
            LR_a = params.l * (1 - (a ** params.gamma_l)) if a > 0 else params.l

            # Damage intensity: D(x) = x^gamma_d
            D_x = x ** params.gamma_d if x > 0 else 0

            L[i, j] = C_a + LR_a * D_x

    return L


def compute_loss_components(params: LossParameters):
    """Return protection, damage, and total loss matrices separately (Table 4).

    Returns continuous float matrices — see the correctness note in
    `compute_loss_matrix`. Round only for display.
    """
    I, J = params.I, params.J
    L_P = np.zeros((I, J))
    L_D = np.zeros((I, J))

    for i in range(I):
        a = i / (I - 1) if I > 1 else 0
        for j in range(J):
            x = j / (J - 1) if J > 1 else 0
            C_a = params.c * (a ** params.gamma_c) if a > 0 else 0
            LR_a = params.l * (1 - (a ** params.gamma_l)) if a > 0 else params.l
            D_x = x ** params.gamma_d if x > 0 else 0
            L_P[i, j] = C_a
            L_D[i, j] = LR_a * D_x

    return L_P, L_D


def forecaster_loss_matrix() -> np.ndarray:
    """Return the hypothetical forecaster loss function (Table 5).

    Forecasters face reputational losses from false alarms and missed events.
    This is a hand-specified example showing higher losses for false alarms
    at low severity and for missed events at high severity.
    """
    return np.array([
        [0,  10, 70, 100],   # green
        [20,  0, 10,  70],   # yellow
        [50, 10,  0,  10],   # amber
        [70, 40, 20,   0],   # red
    ])


# =============================================================================
# Section 4: Decision Rules — Eq. 3.1 and Appendix A
# =============================================================================

def bayes_rule(p_x_given_y: np.ndarray, loss_matrix: np.ndarray) -> int:
    """Compute the optimal warning using the Bayes rule (Eq. 3.1).

    a*(y) = argmin_a  E[L(a, X) | Y=y]
          = argmin_a  sum_x  L(a, x) * p(x | y)

    Args:
        p_x_given_y: Probability vector p(x=1|y), ..., p(x=4|y)
        loss_matrix: I x J matrix L(a, x)

    Returns:
        Optimal warning level (1-indexed)
    """
    expected_losses = loss_matrix @ p_x_given_y  # shape (I,)
    return int(np.argmin(expected_losses) + 1)


def expected_loss(p_x_given_y: np.ndarray, loss_matrix: np.ndarray) -> np.ndarray:
    """Compute expected loss for each warning level."""
    return loss_matrix @ p_x_given_y


def morule(z: np.ndarray, m: int = 51) -> int:
    """Met Office warning rule (MOrule) — Appendix Eq. A1.

    Uses the likelihood-impact matrix (Figure 2) to determine warnings.
    The rule computes exceedance frequencies from ensemble forecasts and
    maps them to a warning level.

    d(z) = 1 + I(f1>0.4 || f2>0 || f3>0)
             + I(f2>0.4 || f3>0.2)
             + I(f3>0.6)

    where f1 = 1 - theta_1, f2 = theta_3 + theta_4, f3 = theta_4,
    and theta_j = p(x=j|z) from the ENS model.
    """
    # Compute theta probabilities from ensemble
    theta = np.zeros(4)
    theta[0] = np.sum(z[0:4]) / m   # very low
    theta[1] = np.sum(z[4:6]) / m   # low
    theta[2] = z[6] / m             # medium
    theta[3] = z[7] / m             # high

    # Exceedance frequencies
    f1 = 1 - theta[0]               # prob of exceeding 'very low'
    f2 = theta[2] + theta[3]        # prob of 'medium' or 'high'
    f3 = theta[3]                   # prob of 'high'

    # Indicator function
    def I(condition):
        return 1 if condition else 0

    d = 1 + I(f1 > 0.4 or f2 > 0 or f3 > 0) \
          + I(f2 > 0.4 or f3 > 0.2) \
          + I(f3 > 0.6)

    return d


# =============================================================================
# Section 5: Forecast Verification — Eqs. 4.5 and Appendix B–C
# =============================================================================

def brier_score(theta: np.ndarray, x_obs: np.ndarray, category: int) -> float:
    """Compute the Brier score for a specific category (Eq. 4.5).

    B_j = (1/n) * sum_{t=1}^{n} (theta_j(t) - I(x(t)=j))^2

    Args:
        theta: Array of shape (n,) with predicted probabilities for category j.
        x_obs: Array of shape (n,) with observed categories (1-indexed).
        category: The category j to evaluate (1-indexed).

    Returns:
        Brier score (lower is better).
    """
    indicator = (x_obs == category).astype(float)
    return np.mean((theta - indicator) ** 2)


def brier_scores_all(p_x_all: np.ndarray, x_obs: np.ndarray) -> np.ndarray:
    """Compute Brier scores for all 4 categories.

    Args:
        p_x_all: Array of shape (n, 4) with predicted probabilities.
        x_obs: Array of shape (n,) with observed categories.

    Returns:
        Array of 4 Brier scores, one per category.
    """
    scores = np.zeros(4)
    for j in range(4):
        scores[j] = brier_score(p_x_all[:, j], x_obs, j + 1)
    return scores


def bootstrap_brier_ci(p_x_all: np.ndarray, x_obs: np.ndarray,
                       n_bootstrap: int = 1000, alpha: float = 0.05,
                       rng: Optional[np.random.Generator] = None
                       ) -> tuple:
    """Generic bootstrap confidence interval for Brier scores.

    IMPORTANT — this is a simplified approximation, not a literal
    reproduction of Appendix B. It resamples the (theta(t), x(t)) pairs
    jointly and recomputes the Brier score, treating the already-fitted
    probability forecasts theta(t) as fixed rather than re-estimating the
    underlying model (p(x) for CLIM, or the contingency table for CAL) on
    each bootstrap replicate. Appendix B specifies model-specific
    procedures instead:

      - CLIM/CAL (Appendix B(i)): resample the *estimation-period* index t,
        refit p(x) or the p(y|x) contingency table on the resampled data,
        then recompute theta(t) for the (fixed) evaluation period.
        Use `bootstrap_brier_ci_clim` for an exact version of this for
        CLIM, built from the real Table 3 counts.

      - ENS (Appendix B(ii)): treat theta(t) as the posterior mean of a
        Dirichlet(alpha') distribution with alpha' = counts + 1, and
        redraw theta(t) from that posterior on each replicate.
        Use `bootstrap_brier_ci_ens` for an exact version of this, built
        from the real ensemble counts recovered from the evaluation data.

    Use this generic function only when you don't have access to the raw
    estimation-period pairs or raw ensemble counts needed for the
    model-specific procedures above.

    Returns:
        (scores, lower, upper): Each is an array of shape (4,).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(x_obs)
    boot_scores = np.zeros((n_bootstrap, 4))

    for s in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_scores[s] = brier_scores_all(p_x_all[idx], x_obs[idx])

    scores = brier_scores_all(p_x_all, x_obs)
    lower = np.quantile(boot_scores, alpha / 2, axis=0)
    upper = np.quantile(boot_scores, 1 - alpha / 2, axis=0)
    return scores, lower, upper


def bootstrap_brier_ci_clim(x_estimation: np.ndarray, x_obs_eval: np.ndarray,
                             n_bootstrap: int = 1000, alpha: float = 0.05,
                             rng: Optional[np.random.Generator] = None) -> tuple:
    """Exact Appendix B(i) bootstrap CI for model CLIM.

    Resamples the estimation-period observations x_estimation (n=324 in the
    paper) with replacement, re-estimates p(x) = n_j/n (Eq. 4.1) from each
    resample, applies that refit p(x) as theta(t) for every t in the fixed
    evaluation period, and computes the Brier score against the real
    evaluation-period observations x_obs_eval.

    Args:
        x_estimation: Array of observed categories in {1,2,3,4} for the
            estimation period (e.g. reconstructed from Table 3's real
            marginal counts: 284 ones, 17 twos, 6 threes, 17 fours).
        x_obs_eval: Array of observed categories for the evaluation period.

    Returns:
        (scores, lower, upper): Each is an array of shape (4,).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_est = len(x_estimation)
    n_eval = len(x_obs_eval)
    boot_scores = np.zeros((n_bootstrap, 4))

    for s in range(n_bootstrap):
        resample = x_estimation[rng.integers(0, n_est, size=n_est)]
        counts = np.array([np.sum(resample == j) for j in range(1, 5)])
        p_x = counts / n_est  # Eq. 4.1 refit
        theta = np.tile(p_x, (n_eval, 1))
        boot_scores[s] = brier_scores_all(theta, x_obs_eval)

    p_x_point = np.array([np.sum(x_estimation == j) for j in range(1, 5)]) / n_est
    theta_point = np.tile(p_x_point, (n_eval, 1))
    scores = brier_scores_all(theta_point, x_obs_eval)
    lower = np.quantile(boot_scores, alpha / 2, axis=0)
    upper = np.quantile(boot_scores, 1 - alpha / 2, axis=0)
    return scores, lower, upper


def bootstrap_brier_ci_ens(ensemble_counts: np.ndarray, x_obs: np.ndarray,
                            m: int = 51, n_bootstrap: int = 1000,
                            alpha: float = 0.05,
                            rng: Optional[np.random.Generator] = None) -> tuple:
    """Exact Appendix B(ii) bootstrap CI for model ENS.

    Per Appendix B(ii): theta(t) is treated as the mean of a posterior
    Dir(alpha') with alpha' = (e_1(t)+1, ..., e_4(t)+1), where e_j(t) is the
    number of ensemble members in category j of the state of nature (not
    the 8-category forecast z — these are already collapsed to the 4
    x-categories per Eq. 4.4). On each bootstrap replicate, a fresh
    theta(t) is drawn from that Dirichlet posterior for every t, and the
    Brier score is recomputed against the fixed observations.

    Args:
        ensemble_counts: Array of shape (n, 4) with integer ensemble member
            counts e_j(t) per x-category (recoverable from the ENS model's
            theta(t) * m when only theta is available, as in the paper's
            supplementary probs.R file).
        x_obs: Array of shape (n,) with observed categories.
        m: Number of ensemble members (51 in the paper).

    Returns:
        (scores, lower, upper): Each is an array of shape (4,).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = ensemble_counts.shape[0]
    alpha_post = ensemble_counts + 1  # Dir(alpha') posterior, shape (n, 4)
    boot_scores = np.zeros((n_bootstrap, 4))

    for s in range(n_bootstrap):
        theta_s = np.array([rng.dirichlet(alpha_post[t]) for t in range(n)])
        boot_scores[s] = brier_scores_all(theta_s, x_obs)

    # Point estimate uses the raw (unsmoothed) ensemble frequencies per Eq. 4.4,
    # matching the paper's reported Fig. 4 bar heights.
    theta_point = ensemble_counts / m
    scores = brier_scores_all(theta_point, x_obs)
    lower = np.quantile(boot_scores, alpha / 2, axis=0)
    upper = np.quantile(boot_scores, 1 - alpha / 2, axis=0)
    return scores, lower, upper


def reliability_data(theta: np.ndarray, x_obs: np.ndarray,
                     category: int, n_bins: int = 10):
    """Compute reliability diagram data for a specific category (Appendix C).

    Bins forecast probabilities theta_j(t) and, per Appendix C, plots the
    observed relative frequency b_bar_g against the *mean forecast
    probability* theta_bar_g in each bin g — not the fixed bin midpoint.
    Reliable forecasts should lie on the diagonal.

    Returns:
        mean_forecast: mean of theta(t) within each bin (theta_bar_g);
            NaN for empty bins.
        obs_freq: observed frequency of the event in each bin (b_bar_g);
            NaN for empty bins.
        counts: number of forecasts in each bin
    """
    indicator = (x_obs == category).astype(float)
    bin_edges = np.linspace(0, 1, n_bins + 1)

    mean_forecast = np.full(n_bins, np.nan)
    obs_freq = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)

    for b in range(n_bins):
        mask = (theta >= bin_edges[b]) & (theta < bin_edges[b + 1])
        if b == n_bins - 1:  # include right edge for last bin
            mask = (theta >= bin_edges[b]) & (theta <= bin_edges[b + 1])
        counts[b] = np.sum(mask)
        if counts[b] > 0:
            obs_freq[b] = np.mean(indicator[mask])
            mean_forecast[b] = np.mean(theta[mask])

    return mean_forecast, obs_freq, counts


def reliability_consistency_bars(theta: np.ndarray, category: int,
                                  n_bins: int = 10, n_bootstrap: int = 1000,
                                  alpha: float = 0.05,
                                  rng: Optional[np.random.Generator] = None):
    """95% consistency bars for a reliability diagram (Appendix C).

    Following the approach attributed to the R package 'SpecsVerification':
    assuming the forecasts theta(t) ARE reliable, simulate binary outcomes
    z(t) ~ Bernoulli(theta(t)), bin by theta(t) exactly as in
    `reliability_data`, and compute the resulting observed frequency per
    bin. Repeating this many times gives the sampling distribution of the
    observed frequency that would be expected under reliability alone —
    the consistency bars are the empirical quantiles of that distribution,
    plotted at the bin's mean forecast probability.

    Args:
        theta: Array of shape (n,) — the forecast probabilities used to
            construct the diagram (same theta(t) passed to reliability_data
            for this category).
        category: unused directly (kept for API symmetry / documentation);
            simulation only depends on theta(t) under the reliability
            assumption Pr(z(t)=1) = theta(t).

    Returns:
        (mean_forecast, lower, upper, counts): each of shape (n_bins,).
        mean_forecast/counts match what `reliability_data` would compute
        from theta alone (independent of the simulated outcomes).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(theta)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(theta, bin_edges) - 1, 0, n_bins - 1)

    mean_forecast = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = bin_idx == b
        counts[b] = np.sum(mask)
        if counts[b] > 0:
            mean_forecast[b] = np.mean(theta[mask])

    boot_freq = np.full((n_bootstrap, n_bins), np.nan)
    for s in range(n_bootstrap):
        z = (rng.random(n) < theta).astype(float)  # simulate under reliability
        for b in range(n_bins):
            mask = bin_idx == b
            if counts[b] > 0:
                boot_freq[s, b] = np.mean(z[mask])

    lower = np.nanquantile(boot_freq, alpha / 2, axis=0)
    upper = np.nanquantile(boot_freq, 1 - alpha / 2, axis=0)
    return mean_forecast, lower, upper, counts


# =============================================================================
# Section 6: Warning System — Full pipeline
# =============================================================================

class BayesianWarningSystem:
    """Complete Bayesian Early Warning System.

    Integrates probability models, loss functions, and decision rules
    into a coherent framework for issuing and evaluating hazard warnings.
    """

    def __init__(self, prob_model, loss_matrix: np.ndarray):
        """
        Args:
            prob_model: One of ModelCLIM, ModelCAL, ModelENS, ModelPERF.
            loss_matrix: I x J loss matrix L(a, x).
        """
        self.prob_model = prob_model
        self.loss_matrix = loss_matrix

    def issue_warning(self, forecast_info, **kwargs) -> dict:
        """Issue an optimal warning for a single forecast.

        Args:
            forecast_info: For CAL/CLIM: modal label y (int).
                          For ENS: forecast vector z (array of 8).
                          For PERF: true state x (int).

        Returns:
            Dictionary with warning level, probabilities, expected losses.
        """
        model = self.prob_model

        if isinstance(model, ModelCLIM):
            p_x = model.predict(forecast_info)
        elif isinstance(model, ModelCAL):
            p_x = model.predict(forecast_info)
        elif isinstance(model, ModelENS):
            p_x = model.predict_from_z(forecast_info)
        elif isinstance(model, ModelPERF):
            p_x = model.predict(forecast_info)
        else:
            raise ValueError(f"Unknown model type: {type(model)}")

        el = expected_loss(p_x, self.loss_matrix)
        warning = int(np.argmin(el) + 1)

        return {
            "warning": warning,
            "warning_label": WARNING_LABELS[warning],
            "p_x_given_y": p_x,
            "expected_losses": el,
            "min_expected_loss": el[warning - 1],
        }

    def evaluate(self, data: EnsembleData,
                 use_morule: bool = False) -> dict:
        """Evaluate the warning system over an evaluation period.

        Sequentially issues warnings and tracks cumulative losses.

        Args:
            data: Evaluation period data.
            use_morule: If True, also compute MOrule warnings.

        Returns:
            Dictionary with warnings, losses, and cumulative losses.
        """
        n = data.n
        warnings = np.zeros(n, dtype=int)
        losses = np.zeros(n)
        expected_losses_all = np.zeros((n, self.loss_matrix.shape[0]))
        p_x_all = np.zeros((n, 4))

        morule_warnings = np.zeros(n, dtype=int) if use_morule else None
        morule_losses = np.zeros(n) if use_morule else None

        y = data.modal_labels

        for t in range(n):
            # Issue Bayes-optimal warning
            if isinstance(self.prob_model, ModelENS):
                result = self.issue_warning(data.forecasts_z[t])
            elif isinstance(self.prob_model, ModelPERF):
                result = self.issue_warning(data.observations[t])
            else:
                result = self.issue_warning(y[t])

            warnings[t] = result["warning"]
            p_x_all[t] = result["p_x_given_y"]
            expected_losses_all[t] = result["expected_losses"]

            # Actual loss incurred given the true state
            x_true = data.observations[t]
            losses[t] = self.loss_matrix[warnings[t] - 1, x_true - 1]

            # MOrule comparison
            if use_morule:
                morule_warnings[t] = morule(data.forecasts_z[t], data.m)
                morule_losses[t] = self.loss_matrix[
                    morule_warnings[t] - 1, x_true - 1
                ]

        result = {
            "warnings": warnings,
            "losses": losses,
            "cumulative_losses": np.cumsum(losses),
            "p_x_all": p_x_all,
            "expected_losses_all": expected_losses_all,
        }

        if use_morule:
            result["morule_warnings"] = morule_warnings
            result["morule_losses"] = morule_losses
            result["morule_cumulative_losses"] = np.cumsum(morule_losses)

        return result


# =============================================================================
# Section 7: Continuous Optimal Rule — Appendix Eq. A3
# =============================================================================

def continuous_optimal_warning(expected_Dx: float, params: LossParameters) -> float:
    """Compute the continuous optimal warning level (Appendix Eq. A3).

    a*(y) = (gamma_l / gamma_c * E[D(x)] / (c/l))^{1/(gamma_c - gamma_l)}

    This is the analytic solution for the continuum limit where a, x in [0,1].
    The result is clipped to [0, 1].

    Args:
        expected_Dx: E[D(x)] = E[x^{gamma_d}] under p(x|y).
        params: Loss function parameters.

    Returns:
        Optimal continuous warning level in [0, 1].
    """
    lam = expected_Dx / (params.c / params.l)
    exponent = 1.0 / (params.gamma_c - params.gamma_l)

    base = (params.gamma_l / params.gamma_c) * lam

    if base <= 0:
        return 0.0

    a_star = base ** exponent
    return float(np.clip(a_star, 0.0, 1.0))


# =============================================================================
# Section 7b: Real Data Loaders (from the paper's supplementary material)
# =============================================================================

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def load_real_evaluation_data(csv_path: Optional[str] = None) -> dict:
    """Load the real 278-point evaluation-period data (winter 2013-2014).

    This reproduces the exact theta(t) probability forecasts and observed
    states x(t) that the paper used to produce Figures 4-7 and Table 6,
    recovered from the electronic supplementary material's `probs.R` and
    `X4.pred.R` (figshare DOI 10.6084/m9.figshare.4038066).

    Args:
        csv_path: Path to evaluation_period_2013_2014.csv. Defaults to a
            file of that name next to this module.

    Returns:
        dict with keys 'x_obs' (shape (n,)) and 'CLIM', 'CAL', 'ENS', 'PERF'
        (each shape (n, 4)).
    """
    if csv_path is None:
        csv_path = os.path.join(_THIS_DIR, "evaluation_period_2013_2014.csv")

    x_obs = []
    models = {"CLIM": [], "CAL": [], "ENS": [], "PERF": []}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x_obs.append(int(row["x_obs"]))
            for name in models:
                models[name].append([float(row[f"{name}_{j}"]) for j in (1, 2, 3, 4)])

    result = {"x_obs": np.array(x_obs, dtype=int)}
    for name, rows in models.items():
        result[name] = np.array(rows)
    return result


def load_table3_contingency(csv_path: Optional[str] = None) -> np.ndarray:
    """Load the real Table 3 contingency table n_{k,j} (estimation period).

    Rows are forecast categories k=1..8, columns are observed categories
    j=1..4. Sums to n=324, matching the paper's stated estimation period
    size, and its column marginals reproduce the paper's reported
    p(x) = (0.88, 0.05, 0.02, 0.05) (Eq. 4.1) to two decimal places.

    Args:
        csv_path: Path to table3_contingency.csv. Defaults to a file of
            that name next to this module.

    Returns:
        Array of shape (8, 4), dtype int.
    """
    if csv_path is None:
        csv_path = os.path.join(_THIS_DIR, "table3_contingency.csv")

    table = np.zeros((8, 4), dtype=int)
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = int(row["forecast_k"]) - 1
            table[k] = [int(row[f"obs_j{j}"]) for j in (1, 2, 3, 4)]
    return table


def reconstruct_estimation_period_x(table3: Optional[np.ndarray] = None) -> np.ndarray:
    """Reconstruct the real estimation-period sequence of observed
    categories x(t) implied by Table 3's column marginals (order within
    the period is not recoverable, but the marginal counts are real and
    exact, which is all model CLIM needs for refitting during bootstrap).

    Returns:
        Array of shape (324,) — 284 ones, 17 twos, 6 threes, 17 fours.
    """
    if table3 is None:
        table3 = load_table3_contingency()
    counts = table3.sum(axis=0)  # marginal n_j for j=1..4
    return np.concatenate([np.full(c, j + 1) for j, c in enumerate(counts)])


def load_pprob_calibration(csv_path: Optional[str] = None) -> np.ndarray:
    """Load the real fitted CAL model p(x|y) for y=1..8 (paper's Figure 3).

    Returns:
        Array of shape (8, 4).
    """
    if csv_path is None:
        csv_path = os.path.join(_THIS_DIR, "pprob_calibration_by_modal_label.csv")

    table = np.zeros((8, 4))
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y = int(row["modal_label_y"]) - 1
            table[y] = [float(row[f"p_x{j}"]) for j in (1, 2, 3, 4)]
    return table


# =============================================================================
# Section 8: Synthetic Data Generator
# =============================================================================

def generate_synthetic_data(n_est: int = 324, n_eval: int = 278,
                            m: int = 51,
                            seed: int = 42) -> tuple:
    """Generate synthetic observation-forecast pairs mimicking the paper's setup.

    Creates realistic-looking data with:
    - Observations x in {1,2,3,4} with climatological skew toward low values
    - Ensemble forecasts z with 8 categories, correlated with observations
    - Estimation period and evaluation period

    Returns:
        (estimation_data, evaluation_data): Two EnsembleData objects.
    """
    rng = np.random.default_rng(seed)

    def _generate_period(n):
        # Climatological probabilities (heavily skewed toward low, matching paper)
        p_x = np.array([0.88, 0.05, 0.02, 0.05])
        x = rng.choice([1, 2, 3, 4], size=n, p=p_x)

        z = np.zeros((n, 8), dtype=int)
        for t in range(n):
            # Build ensemble forecast correlated with true state
            if x[t] == 1:
                # Most members predict low categories
                probs = np.array([0.35, 0.30, 0.15, 0.10, 0.05, 0.03, 0.01, 0.01])
            elif x[t] == 2:
                probs = np.array([0.10, 0.15, 0.15, 0.15, 0.15, 0.15, 0.10, 0.05])
            elif x[t] == 3:
                probs = np.array([0.05, 0.05, 0.10, 0.10, 0.15, 0.20, 0.20, 0.15])
            else:  # x[t] == 4
                probs = np.array([0.02, 0.03, 0.05, 0.05, 0.10, 0.15, 0.25, 0.35])

            z[t] = rng.multinomial(m, probs)

        return EnsembleData(observations=x, forecasts_z=z, m=m)

    est_data = _generate_period(n_est)
    eval_data = _generate_period(n_eval)
    return est_data, eval_data


# =============================================================================
# Section 9: Utility / Display Functions
# =============================================================================

def print_loss_table(loss_matrix: np.ndarray, title: str = "Loss Table L(a, x)"):
    """Pretty-print a loss matrix, rounded to integers for display only
    (matching the paper's printed Tables 4-5). The underlying matrix used
    for decisions should remain the continuous values from
    `compute_loss_matrix` — do not round before calling `bayes_rule`.
    """
    print(f"\n{title}")
    print("-" * 50)
    header = f"{'':>10}" + "".join(f"{'x=' + str(j+1):>10}" for j in range(loss_matrix.shape[1]))
    print(header)
    for i in range(loss_matrix.shape[0]):
        label = WARNING_LABELS.get(i + 1, f"a={i+1}")
        row = f"{label:>10}" + "".join(
            f"{round(loss_matrix[i, j]):>10}" for j in range(loss_matrix.shape[1])
        )
        print(row)


def print_warning_rule(data: EnsembleData, model, loss_matrix: np.ndarray,
                       title: str = "Bayes Warning Rule"):
    """Print the optimal warning for each modal forecast label (Table 6)."""
    print(f"\n{title}")
    print("-" * 60)
    header = f"{'modal y':>10}" + "".join(f"{k:>8}" for k in range(1, 9))
    print(header)
    warnings_row = f"{'warning':>10}"
    for y in range(1, 9):
        if isinstance(model, ModelCAL) or isinstance(model, ModelCLIM):
            p_x = model.predict(y)
        else:
            continue
        w = bayes_rule(p_x, loss_matrix)
        warnings_row += f"{WARNING_LABELS[w]:>8}"
    print(warnings_row)


def summarize_warnings(warnings: np.ndarray, label: str = ""):
    """Print frequency table of issued warnings."""
    print(f"\nWarning distribution{' — ' + label if label else ''}:")
    for w in range(1, 5):
        count = np.sum(warnings == w)
        pct = 100 * count / len(warnings)
        print(f"  {WARNING_LABELS[w]:>8}: {count:4d} ({pct:5.1f}%)")
