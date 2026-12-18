"""Loads the trained artifacts and turns a transaction into a scored,
explained decision. Kept free of web code so it can be tested on its own."""

import json
import time
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    DEFAULT_THRESHOLD,
    DRIFT_WINDOW,
    EXAMPLES_FILE,
    FEATURES,
    METADATA_FILE,
    MODEL_FILE,
    REFERENCE_FILE,
    SCALER_FILE,
    TOP_REASONS,
)
from .explain import Explainer, plain_english_summary, top_reasons
from .monitoring import Monitor
from .pipeline import apply_scaler


class FraudService:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR, threshold: float = DEFAULT_THRESHOLD):
        artifacts_dir = Path(artifacts_dir)
        self.model = joblib.load(artifacts_dir / MODEL_FILE)
        self.scaler = joblib.load(artifacts_dir / SCALER_FILE)
        self.metadata = json.loads((artifacts_dir / METADATA_FILE).read_text())
        self.examples = json.loads((artifacts_dir / EXAMPLES_FILE).read_text())
        reference = json.loads((artifacts_dir / REFERENCE_FILE).read_text())
        if self.metadata["features"] != FEATURES:
            raise ValueError("Artifacts were trained on a different feature list")
        self.threshold = threshold
        self.model_version = self.metadata["model_version"]
        self.explainer = Explainer(self.model)
        self.monitor = Monitor(reference, FEATURES, window=DRIFT_WINDOW)

    def predict(self, transactions: list[dict], explain: bool = True) -> list[dict]:
        start = time.perf_counter()
        raw = pd.DataFrame(transactions, columns=FEATURES).astype(float)
        X = apply_scaler(raw, self.scaler)
        proba = self.model.predict_proba(X)[:, 1]
        contributions = self.explainer.fraud_contributions(X) if explain else None
        latency_ms = round((time.perf_counter() - start) * 1000 / len(raw), 2)

        results = []
        for i, p in enumerate(proba):
            flagged = bool(p >= self.threshold)
            explanation = None
            if explain:
                reasons = top_reasons(contributions[i], FEATURES, raw.iloc[i].to_numpy(), TOP_REASONS)
                explanation = {
                    "base_probability": round(self.explainer.base_value, 4),
                    "top_reasons": reasons,
                    "summary": plain_english_summary(reasons),
                }
            results.append(
                {
                    "fraud_probability": round(float(p), 4),
                    "decision": "flag_for_review" if flagged else "approve",
                    "threshold": self.threshold,
                    "explanation": explanation,
                    "model_version": self.model_version,
                    "latency_ms": latency_ms,
                }
            )
            self.monitor.record(raw.iloc[i].to_numpy(), flagged, latency_ms)
        return results
