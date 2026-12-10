"""
Multi-event, lead-time-stratified verification pipeline for comparing
CLIM/ENS/CAL/PERF probability models across multiple discrete events
(e.g. tropical cyclones), extending bayesian_ews.py's single-site,
single-period framework to the small-N, event-clustered setting
described in cal_vs_ens_verification_design.md.

Implements:
  - EventRecord / EventDataset data structures
  - Leave-one-event-out cross-validation splitting (Section 2 of the
    design doc)
  - Pooled CAL/CLIM fitting across training-fold events
  - Event-clustered bootstrap -- resamples whole events, not individual
    records (Section 3)
  - ROC points / AUC across a swept threshold range (Section 5)
  - Lead-time binning (Section 5a)
  - Richardson (2000) cost-loss relative economic value V(alpha)
    (Section 5b), evaluated at the cost-loss-optimal threshold for each
    alpha, not a free sweep

No real data is bundled with this module. Every example in
test_cal_ens_verification.py uses small, explicitly-labelled toy
fixtures whose correct answer is known analytically, to verify the
CODE is correct -- not to produce or imply any finding about real
station or ensemble data.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Callable, Sequence, Tuple

from bayesian_ews import (
    ModelCLIM, ModelCAL, ModelENS, ModelPERF, EnsembleData,
    brier_scores_all, bayes_rule, expected_loss,
    _modal_label_with_tiebreak,
)


# =============================================================================
# Section 1: Data structures
# =============================================================================

@dataclass
class EventRecord:
    """One (event, district, lead-time) forecast-observation pair."""
    event_id: str
    district: str
    lead_time: float          # days before landfall/peak impact
    forecast_z: np.ndarray    # shape (8,), ensemble category counts
    observed_x: int           # 1..K observed severity category
    m: int = 51                # ensemble size


@dataclass
class EventDataset:
    """A collection of EventRecords, possibly spanning many events,
    districts, and lead times."""
    records: List[EventRecord] = field(default_factory=list)

    @property
    def event_ids(self) -> List[str]:
        return sorted(set(r.event_id for r in self.records))

    def filter(self, event_ids=None, districts=None, lead_range=None) -> "EventDataset":
        recs = self.records
        if event_ids is not None:
            keep = set(event_ids)
            recs = [r for r in recs if r.event_id in keep]
        if districts is not None:
            keep = set(districts)
            recs = [r for r in recs if r.district in keep]
        if lead_range is not None:
            lo, hi = lead_range
            recs = [r for r in recs if lo <= r.lead_time <= hi]
        return EventDataset(recs)

    def to_ensemble_data(self, m: Optional[int] = None) -> EnsembleData:
        """Pool every record (regardless of event/district/lead) into a
        single EnsembleData for fitting ModelCLIM/ModelCAL, which don't
        need to know about event structure once pooled."""
        if not self.records:
            raise ValueError("empty EventDataset -- nothing to pool")
        obs = np.array([r.observed_x for r in self.records])
        z = np.array([r.forecast_z for r in self.records])
        if m is None:
            m = self.records[0].m
        return EnsembleData(observations=obs, forecasts_z=z, m=m)


@dataclass
class PredictionRecord:
    """One pooled held-out prediction: every model's p(x) for this
    (event, district, lead-time), plus the eventual observation."""
    event_id: str
    district: str
    lead_time: float
    observed_x: int
    predictions: Dict[str, np.ndarray]  # model name -> shape (K,)


# =============================================================================
# Section 2: Leave-one-event-out cross-validation (design doc Section 2)
# =============================================================================

def leave_one_event_out_splits(dataset: EventDataset):
    """Yield (train_dataset, test_dataset, held_out_event_id) for every
    event in turn. train never contains any record from held_out_event_id
    -- this is the property the unit tests check directly."""
    ids = dataset.event_ids
    for held_out in ids:
        train = dataset.filter(event_ids=[e for e in ids if e != held_out])
        test = dataset.filter(event_ids=[held_out])
        yield train, test, held_out


def run_leave_one_event_out(
    dataset: EventDataset,
    K: int = 4,
    external_clim_prior: Optional[np.ndarray] = None,
) -> List[PredictionRecord]:
    """Run the full leave-one-event-out pipeline: for each held-out
    event, fit CLIM/CAL on the other events (or use an external,
    station-derived CLIM prior -- recommended per the design doc,
    Section 1, since CLIM should come from the long station record, not
    the 8-9 event TIGGE archive), generate CLIM/ENS/CAL/PERF predictions
    for every record in the held-out event, and pool all folds' held-out
    predictions into one list.

    Args:
        dataset: full EventDataset (all events).
        K: number of severity categories.
        external_clim_prior: optional shape-(K,) array. If given, this
            fixed prior is used for CLIM (and as the CAL Bayes-rule
            prior) in every fold instead of refitting CLIM per fold.

    Returns:
        List of PredictionRecord, one per input record, pooled across
        all folds.
    """
    pooled: List[PredictionRecord] = []
    for train, test, held_out in leave_one_event_out_splits(dataset):
        train_data = train.to_ensemble_data()

        cal = ModelCAL()
        cal.fit(train_data)
        if external_clim_prior is not None:
            cal.p_x = np.asarray(external_clim_prior, dtype=float)

        if external_clim_prior is not None:
            clim_p_x = np.asarray(external_clim_prior, dtype=float)
        else:
            clim = ModelCLIM()
            clim.fit(train_data)
            clim_p_x = clim.p_x

        ens = ModelENS()

        for r in test.records:
            y = _modal_label_with_tiebreak(r.forecast_z)
            clim_pred = clim_p_x.copy()
            ens_pred = ens.predict_from_z(r.forecast_z)
            cal_pred = cal.predict(y)
            perf_pred = np.zeros(K)
            perf_pred[r.observed_x - 1] = 1.0

            pooled.append(PredictionRecord(
                event_id=r.event_id,
                district=r.district,
                lead_time=r.lead_time,
                observed_x=r.observed_x,
                predictions={
                    "CLIM": clim_pred,
                    "ENS": ens_pred,
                    "CAL": cal_pred,
                    "PERF": perf_pred,
                },
            ))
    return pooled


# =============================================================================
# Section 3: Event-clustered bootstrap (design doc Section 3)
# =============================================================================

def event_cluster_bootstrap(
    pooled: Sequence[PredictionRecord],
    statistic_fn: Callable[[Sequence[PredictionRecord]], np.ndarray],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap CI that resamples whole EVENTS with replacement, not
    individual records -- required because records within one event are
    not independent (Section 3 of the design doc). Every occurrence of a
    resampled event contributes all of its records again.

    Returns:
        (point_estimate, lower, upper), each whatever shape statistic_fn
        returns (e.g. shape (K,) for per-category Brier scores).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    by_event: Dict[str, List[PredictionRecord]] = {}
    for r in pooled:
        by_event.setdefault(r.event_id, []).append(r)
    event_ids = sorted(by_event.keys())
    n = len(event_ids)

    point_estimate = np.asarray(statistic_fn(pooled))
    boot_stats = []
    for _ in range(n_bootstrap):
        resampled_ids = rng.choice(event_ids, size=n, replace=True)
        resampled_records: List[PredictionRecord] = []
        for eid in resampled_ids:
            resampled_records.extend(by_event[eid])
        boot_stats.append(statistic_fn(resampled_records))
    boot_stats = np.array(boot_stats)

    lower = np.quantile(boot_stats, alpha / 2, axis=0)
    upper = np.quantile(boot_stats, 1 - alpha / 2, axis=0)
    return point_estimate, lower, upper


def brier_statistic(model_name: str, K: int = 4):
    """Build a statistic_fn(records) -> shape-(K,) Brier scores, for use
    with event_cluster_bootstrap."""
    def _stat(records: Sequence[PredictionRecord]) -> np.ndarray:
        x_obs = np.array([r.observed_x for r in records])
        p_x_all = np.array([r.predictions[model_name] for r in records])
        return brier_scores_all(p_x_all, x_obs)
    return _stat


# =============================================================================
# Section 4: Lead-time binning (design doc Section 5a)
# =============================================================================

def bin_by_lead_time(
    pooled: Sequence[PredictionRecord],
    bin_edges: Sequence[Tuple[float, float]],
) -> Dict[str, List[PredictionRecord]]:
    """bin_edges: list of (lo, hi) tuples, inclusive on both ends."""
    bins: Dict[str, List[PredictionRecord]] = {}
    for lo, hi in bin_edges:
        label = f"{lo}-{hi}d"
        bins[label] = [r for r in pooled if lo <= r.lead_time <= hi]
    return bins


# =============================================================================
# Section 5: ROC points and AUC (design doc Section 5, "full ROC curve")
# =============================================================================

def exceedance_prob(records: Sequence[PredictionRecord], model_name: str, category_k: int) -> np.ndarray:
    """P(X >= category_k) under model_name, for every record."""
    return np.array([np.sum(r.predictions[model_name][category_k - 1:]) for r in records])


def observed_exceedance(records: Sequence[PredictionRecord], category_k: int) -> np.ndarray:
    """1 if the observed category was >= category_k, else 0."""
    return np.array([1 if r.observed_x >= category_k else 0 for r in records], dtype=int)


def roc_points(
    forecast_prob: np.ndarray,
    observed_binary: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Sweep decision threshold t (warn iff forecast_prob > t) and compute
    POD, POFD (false alarm RATE, FA/(FA+CorrectRej)), and the false alarm
    RATIO (FA/(FA+Hits)) at each threshold -- the ambiguity flagged in
    the design doc is resolved here by returning both, explicitly named.

    Returns dict with keys: thresholds, POD, POFD, FAR_ratio.
    """
    if thresholds is None:
        # Include a point strictly below the minimum and strictly above the
        # maximum forecast probability so both ROC corners -- "always warn"
        # (t < min) and "never warn" (t > max) -- are actually reached, not
        # just approximated by the extreme data values themselves.
        lo, hi = float(np.min(forecast_prob)), float(np.max(forecast_prob))
        eps = 1e-6
        thresholds = np.unique(np.concatenate([[lo - eps, hi + eps], forecast_prob]))
    thresholds = np.sort(thresholds)

    POD = np.full(len(thresholds), np.nan)
    POFD = np.full(len(thresholds), np.nan)
    FAR_ratio = np.full(len(thresholds), np.nan)

    for i, t in enumerate(thresholds):
        warn = forecast_prob > t
        hits = np.sum(warn & (observed_binary == 1))
        misses = np.sum((~warn) & (observed_binary == 1))
        false_alarms = np.sum(warn & (observed_binary == 0))
        correct_neg = np.sum((~warn) & (observed_binary == 0))

        if hits + misses > 0:
            POD[i] = hits / (hits + misses)
        if false_alarms + correct_neg > 0:
            POFD[i] = false_alarms / (false_alarms + correct_neg)
        if false_alarms + hits > 0:
            FAR_ratio[i] = false_alarms / (false_alarms + hits)

    return {"thresholds": thresholds, "POD": POD, "POFD": POFD, "FAR_ratio": FAR_ratio}


def auc_from_roc(pofd: np.ndarray, pod: np.ndarray) -> float:
    """Trapezoidal AUC. NaNs (degenerate thresholds with no positive or
    no negative cases) are dropped before integrating.

    Sorts by (POFD ascending, POD ascending) rather than POFD alone: as
    the decision threshold decreases, both POD and POFD are non-
    decreasing, so ties in POFD must be broken by ascending POD to keep
    the (POFD, POD) sequence itself non-decreasing -- otherwise a
    perfect classifier's vertical jump from POD=0 to POD=1 at POFD=0 can
    be traversed in the wrong direction and its area silently discarded
    (verified against the toy perfect-classifier fixture, which requires
    AUC=1 exactly)."""
    mask = ~(np.isnan(pofd) | np.isnan(pod))
    pofd, pod = pofd[mask], pod[mask]
    order = np.lexsort((pod, pofd))  # primary key: pofd, secondary key: pod
    pofd, pod = pofd[order], pod[order]
    trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(trapezoid(pod, pofd))


# =============================================================================
# Section 6: Richardson (2000) cost-loss relative economic value
# (design doc Section 5b)
# =============================================================================

def relative_value(alpha: float, s: float, H: float, F: float) -> float:
    """Richardson (2000) cost-loss relative value, V(alpha).

    alpha: cost-loss ratio c/l (= p*/(1-p*) for the corresponding
        Bayes-optimal binary threshold p*).
    s: base rate (climatological frequency of the verifying event).
    H: hit rate / POD.
    F: false alarm RATE (POFD = FA/(FA+CorrectRej)) -- not the ratio.

    Returns V in [-inf, 1]; V=1 means as good as perfect information,
    V=0 means no better than the climatology-optimal decision at this
    alpha, V<0 means worse than climatology. NaN if alpha's climatology
    expense equals the perfect-information expense (degenerate: s=0
    or s=1).
    """
    clim = min(alpha, s)
    perfect = alpha * s
    denom = clim - perfect
    if denom == 0:
        return float("nan")
    fcst = alpha * (H * s + F * (1 - s)) + (1 - H) * s
    return (clim - fcst) / denom


def value_curve(
    forecast_prob: np.ndarray,
    observed_binary: np.ndarray,
    alphas: np.ndarray,
    s: Optional[float] = None,
) -> np.ndarray:
    """V(alpha) swept across alphas, using -- at each alpha -- the
    cost-loss-optimal decision (warn iff forecast_prob > alpha), per
    Richardson (2000). This is NOT a free ROC threshold sweep: the
    threshold is tied to alpha at every point, since a rational decision-
    maker with that cost-loss ratio would act at exactly that threshold
    (Eq. 3.1 / Economou Section 3).
    """
    if s is None:
        s = float(np.mean(observed_binary))
    values = np.full(len(alphas), np.nan)
    for i, a in enumerate(alphas):
        warn = forecast_prob > a
        hits = np.sum(warn & (observed_binary == 1))
        misses = np.sum((~warn) & (observed_binary == 1))
        false_alarms = np.sum(warn & (observed_binary == 0))
        correct_neg = np.sum((~warn) & (observed_binary == 0))
        H = hits / (hits + misses) if (hits + misses) > 0 else 0.0
        F = false_alarms / (false_alarms + correct_neg) if (false_alarms + correct_neg) > 0 else 0.0
        values[i] = relative_value(a, s, H, F)
    return values
