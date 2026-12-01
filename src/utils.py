import json
from pathlib import Path

import numpy as np

RANDOM_STATE = 42


def ensure_dirs(*paths):
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def min_max_scale(values):
    values = np.asarray(values, dtype=float)
    min_val = np.min(values)
    max_val = np.max(values)
    denom = max(max_val - min_val, 1e-9)
    return (values - min_val) / denom


def robust_zscore(values):
    values = np.asarray(values, dtype=float)
    median = np.median(values)
    mad = np.median(np.abs(values - median)) + 1e-9
    return (values - median) / (1.4826 * mad)


def derive_energy_labels(scores):
    scores = np.asarray(scores, dtype=float)
    q_low, q_high = np.quantile(scores, [0.33, 0.66])
    labels = np.where(scores < q_low, "LOW", np.where(scores < q_high, "MEDIUM", "HIGH"))
    thresholds = {"q_low": float(q_low), "q_high": float(q_high)}
    return labels, thresholds


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
