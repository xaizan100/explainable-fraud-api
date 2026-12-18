"""Live monitoring: request statistics and input drift.

Drift is measured with the Population Stability Index (PSI). At training time
each feature is cut into 10 bins (deciles of the training data). At serving
time the service compares the share of recent requests that fall into each bin
with the share seen in training. Rule of thumb used in credit risk:
PSI < 0.1 stable, 0.1-0.25 worth watching, > 0.25 significant drift.

Everything is held in memory, so the numbers reset when the service restarts.
That is enough for a single-instance demo; a real deployment would export them
to a metrics system such as Prometheus.
"""

import threading
from collections import deque

import numpy as np

PSI_WATCH = 0.1
PSI_ALERT = 0.25
_EPS = 1e-4


def build_reference(X_train, features, n_bins=10):
    """Bin edges and expected bin shares for each feature, from training data."""
    reference = {}
    for feature in features:
        values = X_train[feature].to_numpy()
        edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1))[1:-1])
        counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
        reference[feature] = {
            "edges": edges.tolist(),
            "expected": (counts / counts.sum()).tolist(),
        }
    return reference


def psi(expected, actual):
    e = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status_for(value):
    if value is None:
        return "not_enough_data"
    if value > PSI_ALERT:
        return "drift"
    if value > PSI_WATCH:
        return "watch"
    return "stable"


class Monitor:
    def __init__(self, reference, features, window=500, min_samples=50):
        self.reference = reference
        self.features = features
        self.min_samples = min_samples
        self._rows = deque(maxlen=window)
        self._latencies = deque(maxlen=window)
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_flagged = 0

    def record(self, raw_row, flagged, latency_ms):
        with self._lock:
            self._rows.append(np.asarray(raw_row, dtype=float))
            self._latencies.append(latency_ms)
            self.total_predictions += 1
            self.total_flagged += int(flagged)

    def drift(self):
        with self._lock:
            rows = np.array(self._rows)
        n = len(rows)
        result = {"window_size": n, "min_samples": self.min_samples, "features": {}}
        for j, feature in enumerate(self.features):
            value = None
            if n >= self.min_samples:
                ref = self.reference[feature]
                bins = np.searchsorted(ref["edges"], rows[:, j], side="right")
                actual = np.bincount(bins, minlength=len(ref["expected"])) / n
                value = round(psi(ref["expected"], actual), 4)
            result["features"][feature] = {"psi": value, "status": status_for(value)}
        statuses = [f["status"] for f in result["features"].values()]
        if n < self.min_samples:
            result["overall"] = "not_enough_data"
        elif "drift" in statuses:
            result["overall"] = "drift"
        elif "watch" in statuses:
            result["overall"] = "watch"
        else:
            result["overall"] = "stable"
        return result

    def stats(self):
        with self._lock:
            lat = np.array(self._latencies) if self._latencies else None
            total, flagged = self.total_predictions, self.total_flagged
        return {
            "total_predictions": total,
            "total_flagged": flagged,
            "flag_rate": round(flagged / total, 4) if total else None,
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 2) if lat is not None else None,
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 2) if lat is not None else None,
        }
