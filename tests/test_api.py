"""Integration tests against the real trained model in artifacts/."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_api.api import app
from fraud_api.config import FEATURES
from fraud_api.pipeline import apply_scaler


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def examples(client):
    return {e["id"].split("-")[0]: e for e in client.get("/examples").json()}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"].startswith("rf-smote-")


def test_model_reproduces_dissertation_results(client):
    """The served model must match the results reported in the dissertation:
    82 of 98 frauds caught (83.7% recall) at 84.5% precision."""
    metrics = client.get("/model").json()["test_metrics"]
    assert metrics["confusion"]["tp"] == 82
    assert metrics["confusion"]["tp"] + metrics["confusion"]["fn"] == 98
    assert metrics["precision"] == pytest.approx(0.8454, abs=1e-4)
    assert metrics["recall"] == pytest.approx(0.8367, abs=1e-4)


def test_caught_fraud_is_flagged_with_reasons(client, examples):
    r = client.post("/predict", json=examples["best_catch"]["transaction"])
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "flag_for_review"
    assert body["fraud_probability"] >= body["threshold"]
    reasons = body["explanation"]["top_reasons"]
    assert len(reasons) == 5
    effects = [abs(x["contribution"]) for x in reasons]
    assert effects == sorted(effects, reverse=True)


def test_missed_fraud_is_approved(client, examples):
    """Known weakness, documented in the model card: this fraud slips through."""
    body = client.post("/predict", json=examples["missed_fraud"]["transaction"]).json()
    assert body["decision"] == "approve"


def test_clear_legit_is_approved(client, examples):
    body = client.post("/predict", json=examples["clear_legit"]["transaction"]).json()
    assert body["decision"] == "approve"
    assert body["fraud_probability"] < 0.05


def test_shap_values_add_up_to_the_prediction(client, examples):
    """SHAP guarantee: base value + every feature's contribution = model output."""
    service = client.app.state.service
    raw = pd.DataFrame([examples["best_catch"]["transaction"]], columns=FEATURES)
    X = apply_scaler(raw, service.scaler)
    total = service.explainer.base_value + service.explainer.fraud_contributions(X)[0].sum()
    assert total == pytest.approx(service.model.predict_proba(X)[0, 1], abs=1e-6)


def test_explain_can_be_switched_off(client, examples):
    body = client.post("/predict?explain=false", json=examples["clear_legit"]["transaction"]).json()
    assert body["explanation"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"Amount": -5},  # negative amount
        {"V1": "abc"},  # not a number
        {"Unexpected": 1},  # unknown field
    ],
)
def test_bad_input_is_rejected(client, examples, change):
    payload = {**examples["clear_legit"]["transaction"], **change}
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_field_is_rejected(client, examples):
    payload = dict(examples["clear_legit"]["transaction"])
    payload.pop("V14")
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_matches_single_predictions(client, examples):
    txs = [e["transaction"] for e in examples.values()]
    batch = client.post("/predict/batch", json={"transactions": txs}).json()["predictions"]
    singles = [client.post("/predict?explain=false", json=t).json() for t in txs]
    assert [b["fraud_probability"] for b in batch] == [s["fraud_probability"] for s in singles]


def test_batch_size_is_limited(client, examples):
    txs = [examples["clear_legit"]["transaction"]] * 101
    assert client.post("/predict/batch", json={"transactions": txs}).status_code == 422


def test_monitoring_reports_traffic(client):
    body = client.get("/monitoring").json()
    assert body["stats"]["total_predictions"] > 0
    assert body["stats"]["latency_ms_p95"] is not None
    assert set(body["drift"]["features"]) == set(FEATURES)


def test_explained_prediction_is_fast_enough(client, examples):
    """Budget for one explained prediction, measured inside the service."""
    times = [
        client.post("/predict", json=examples["best_catch"]["transaction"]).json()["latency_ms"]
        for _ in range(5)
    ]
    assert float(np.median(times)) < 500


def test_demo_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Explainable Fraud Detection" in r.text
