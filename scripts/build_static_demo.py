"""Build the data for the static demo site (site/data.json).

The live demo on GitHub Pages can't run Python, so this script runs the real
served model over real held-out test transactions and saves its outputs:
probabilities, full SHAP explanations and threshold trade-offs. The page then
shows exactly what the API would return for those transactions.

Usage:
    python scripts/build_static_demo.py --data data/creditcard.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fraud_api.config import FEATURES, PROJECT_ROOT, RANDOM_STATE
from fraud_api.pipeline import apply_scaler, load_raw, split
from fraud_api.service import FraudService

N_LEGIT = 150


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "site" / "data.json"))
    args = parser.parse_args(argv)

    service = FraudService()
    s = split(load_raw(args.data))
    X = apply_scaler(s.X_test, service.scaler)
    proba = service.model.predict_proba(X)[:, 1]
    y = s.y_test.to_numpy()

    # Trade-off at every threshold, over the full imbalanced test set.
    thresholds = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = proba >= t
        thresholds.append(
            {
                "t": float(t),
                "tp": int((pred & (y == 1)).sum()),
                "fp": int((pred & (y == 0)).sum()),
                "fn": int((~pred & (y == 1)).sum()),
            }
        )

    # Every test fraud, every false alarm at the default threshold, and a
    # random sample of other legitimate transactions.
    rng = np.random.default_rng(RANDOM_STATE)
    fraud_pos = np.where(y == 1)[0]
    alarm_pos = np.where((y == 0) & (proba >= 0.5))[0]
    other_legit = np.setdiff1d(np.where(y == 0)[0], alarm_pos)
    legit_pos = rng.choice(other_legit, N_LEGIT, replace=False)
    chosen = np.concatenate([fraud_pos, alarm_pos, legit_pos])
    contributions = service.explainer.fraud_contributions(X.iloc[chosen])

    transactions = []
    for k, pos in enumerate(chosen):
        raw = s.X_test.iloc[pos]
        transactions.append(
            {
                "id": int(s.X_test.index[pos]),
                "actual": "fraud" if y[pos] == 1 else "legitimate",
                "p": round(float(proba[pos]), 4),
                "x": [round(float(raw[f]), 4) for f in FEATURES],
                "shap": [round(float(v), 5) for v in contributions[k]],
            }
        )

    meta = service.metadata
    out = {
        "model_version": meta["model_version"],
        "features": FEATURES,
        "base_probability": round(service.explainer.base_value, 4),
        "test_metrics": meta["test_metrics"],
        "test_rows": meta["test_rows"],
        "test_frauds": meta["test_frauds"],
        "thresholds": thresholds,
        "transactions": transactions,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"Wrote {len(transactions)} transactions to {args.out}")


if __name__ == "__main__":
    main()
