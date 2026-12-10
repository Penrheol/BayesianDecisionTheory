"""Sweep smoothing window sizes reusing cached event_data (avoids
reloading TIGGE/ERA5-Land/blend60 data, ~30s, on every window tested)."""
import copy
import os
import pickle

import numpy as np
from sklearn.isotonic import isotonic_regression

from four_category_calibration import load_all_event_records, CUM_THRESHOLDS, HISTORICAL_EVENTS, summarize
from four_event_cal_vs_ens import isotonic_cal_fit_predict
from cal_smoothed import add_smoothed_fraction, add_tapered_smoothed_fraction

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(_THIS_DIR, "event_data_cache.pkl")


def get_event_data():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    event_data = load_all_event_records(verbose=True)
    all_events = ["ditwah"] + HISTORICAL_EVENTS
    for e in all_events:
        for r in event_data[e]:
            r["event"] = e
    with open(CACHE, "wb") as f:
        pickle.dump(event_data, f)
    return event_data


def run_for_window(base_event_data, window, verbose=False, tapered=False, lead_max=15):
    event_data = copy.deepcopy(base_event_data)
    all_events = ["ditwah"] + HISTORICAL_EVENTS
    for e in all_events:
        for name, thresh in CUM_THRESHOLDS.items():
            if tapered:
                add_tapered_smoothed_fraction(event_data[e], name, thresh, w_max=window, lead_max=lead_max)
            else:
                add_smoothed_fraction(event_data[e], name, thresh, window)

    pooled = {name: [] for name in CUM_THRESHOLDS}
    for held_out in all_events:
        train_events = [e for e in all_events if e != held_out]
        train_records = [r for e in train_events for r in event_data[e]]
        test_records = event_data[held_out]

        cal_smooth = {}
        for name, thresh in CUM_THRESHOLDS.items():
            train_prob_smooth = np.array([r["smoothed_frac"][name] for r in train_records])
            train_obs = np.array([1 if r["observed_mm"] >= thresh else 0 for r in train_records])
            test_prob_smooth = np.array([r["smoothed_frac"][name] for r in test_records])
            cal_smooth[name] = isotonic_cal_fit_predict(train_prob_smooth, train_obs, test_prob_smooth)

        triples = np.stack([cal_smooth["Yellow"], cal_smooth["Amber"], cal_smooth["Red"]], axis=1)
        proj = np.array([isotonic_regression(row, increasing=False) for row in triples])
        for name_idx, name in enumerate(["Yellow", "Amber", "Red"]):
            obs = np.array([1 if r["observed_mm"] >= CUM_THRESHOLDS[name] else 0 for r in test_records])
            for i, r in enumerate(test_records):
                pooled[name].append({"cal_smooth": float(proj[i, name_idx]), "observed": int(obs[i])})
    return pooled


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    tapered = "--tapered" in args
    args = [a for a in args if a != "--tapered"]
    windows = [int(x) for x in args] if args else [7]
    base = get_event_data()
    for w in windows:
        label = f"tapered w_max={w}" if tapered else f"flat window={w}"
        print(f"\n{label}")
        pooled = run_for_window(base, w, tapered=tapered)
        for name in ["Yellow", "Amber", "Red"]:
            summarize(pooled[name], "cal_smooth", f"  {name}")
