"""SHAP explanations for single transactions.

The explainer is rebuilt from the model when the service starts instead of
being loaded from a pickle: pickled SHAP explainers often fail to load after a
library upgrade, and TreeExplainer needs nothing but the model itself.
"""

import numpy as np
import pandas as pd
import shap


class Explainer:
    def __init__(self, model):
        self._explainer = shap.TreeExplainer(model)
        expected = np.atleast_1d(self._explainer.expected_value)
        # Probability of the fraud class (index 1) before seeing any features.
        self.base_value = float(expected[-1])

    def fraud_contributions(self, X_scaled: pd.DataFrame) -> np.ndarray:
        """SHAP values for the fraud class, shape (n_rows, n_features)."""
        values = self._explainer.shap_values(X_scaled)
        values = np.asarray(values)
        if values.ndim == 3:  # (rows, features, classes)
            values = values[:, :, 1]
        return values


def top_reasons(contributions, feature_names, raw_values, top_n):
    """The top_n features with the biggest effect, largest first."""
    contributions = np.asarray(contributions, dtype=float)
    order = np.argsort(-np.abs(contributions))[:top_n]
    return [
        {
            "feature": feature_names[i],
            "value": float(raw_values[i]),
            "contribution": round(float(contributions[i]), 4),
            "direction": "towards_fraud" if contributions[i] > 0 else "towards_legitimate",
        }
        for i in order
    ]


def plain_english_summary(reasons, top_n=3):
    """One sentence naming the strongest factors, ported from the dashboard."""
    bits = []
    for r in reasons[:top_n]:
        direction = "pushed it towards fraud" if r["direction"] == "towards_fraud" else (
            "pushed it towards legitimate"
        )
        bits.append(f"{r['feature']} ({direction})")
    return "The strongest factors behind this decision were " + ", ".join(bits) + "."
