"""The static demo must show the same results as the served model."""

import json

from fraud_api.config import FEATURES, PROJECT_ROOT

DATA = json.loads((PROJECT_ROOT / "site" / "data.json").read_text())


def test_threshold_table_matches_model_results():
    at_half = next(r for r in DATA["thresholds"] if r["t"] == 0.5)
    confusion = DATA["test_metrics"]["confusion"]
    assert (at_half["tp"], at_half["fp"], at_half["fn"]) == (confusion["tp"], confusion["fp"], confusion["fn"])


def test_every_test_fraud_is_in_the_demo():
    frauds = [t for t in DATA["transactions"] if t["actual"] == "fraud"]
    assert len(frauds) == DATA["test_frauds"]


def test_explanations_add_up():
    for t in DATA["transactions"]:
        assert len(t["x"]) == len(t["shap"]) == len(FEATURES)
        assert abs(DATA["base_probability"] + sum(t["shap"]) - t["p"]) < 1e-3
