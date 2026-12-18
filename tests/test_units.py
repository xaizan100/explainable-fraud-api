"""Fast unit tests for the pure functions. No trained model needed."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from fraud_api.config import FEATURES
from fraud_api.explain import plain_english_summary, top_reasons
from fraud_api.monitoring import Monitor, build_reference, psi, status_for
from fraud_api.pipeline import apply_scaler


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    df["Amount"] = rng.uniform(0, 500, 200)
    df["Time"] = rng.uniform(0, 170000, 200)
    return df


def test_scaler_only_touches_amount_and_time(frame):
    scaler = StandardScaler().fit(frame[["Amount", "Time"]])
    out = apply_scaler(frame, scaler)
    pcs = [f for f in FEATURES if f.startswith("V")]
    pd.testing.assert_frame_equal(out[pcs], frame[pcs])
    assert abs(out["Amount"].mean()) < 1e-9
    assert list(out.columns) == FEATURES


def test_scaler_does_not_modify_input(frame):
    before = frame.copy()
    apply_scaler(frame, StandardScaler().fit(frame[["Amount", "Time"]]))
    pd.testing.assert_frame_equal(frame, before)


def test_top_reasons_ordered_by_absolute_effect():
    reasons = top_reasons([0.1, -0.5, 0.3], ["a", "b", "c"], [1.0, 2.0, 3.0], top_n=2)
    assert [r["feature"] for r in reasons] == ["b", "c"]
    assert reasons[0]["direction"] == "towards_legitimate"
    assert reasons[1]["direction"] == "towards_fraud"
    assert reasons[0]["value"] == 2.0


def test_summary_names_top_features():
    reasons = top_reasons([0.4, -0.2], ["V14", "Amount"], [0, 0], top_n=2)
    text = plain_english_summary(reasons)
    assert "V14 (pushed it towards fraud)" in text
    assert "Amount (pushed it towards legitimate)" in text


def test_psi_is_zero_for_identical_distributions():
    assert psi([0.25] * 4, [0.25] * 4) == pytest.approx(0.0)


def test_psi_status_thresholds():
    assert status_for(None) == "not_enough_data"
    assert status_for(0.05) == "stable"
    assert status_for(0.2) == "watch"
    assert status_for(0.5) == "drift"


def test_monitor_detects_shifted_amounts(frame):
    reference = build_reference(frame, FEATURES)
    same = Monitor(reference, FEATURES, window=200, min_samples=50)
    shifted = Monitor(reference, FEATURES, window=200, min_samples=50)
    for _, row in frame.iterrows():
        same.record(row.to_numpy(), False, 1.0)
        moved = row.copy()
        moved["Amount"] += 1000  # every request is now far larger than in training
        shifted.record(moved.to_numpy(), False, 1.0)
    assert same.drift()["overall"] == "stable"
    report = shifted.drift()
    assert report["features"]["Amount"]["status"] == "drift"
    assert report["overall"] == "drift"


def test_monitor_waits_for_enough_samples(frame):
    m = Monitor(build_reference(frame, FEATURES), FEATURES, min_samples=50)
    m.record(frame.iloc[0].to_numpy(), True, 2.0)
    assert m.drift()["overall"] == "not_enough_data"
    assert m.stats()["total_flagged"] == 1
