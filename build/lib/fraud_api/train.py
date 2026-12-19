"""Train the model and write every artifact the API needs.

Usage:
    python -m fraud_api.train --data data/creditcard.csv
    python -m fraud_api.train --data data/creditcard.csv --reference-model path/to/best_model.pkl

--reference-model checks that the new model makes exactly the same predictions
as a previously trained one (for example the dissertation's best_model.pkl).
"""

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import __version__
from .config import (
    ARTIFACTS_DIR,
    DEFAULT_THRESHOLD,
    EXAMPLES_FILE,
    FEATURES,
    METADATA_FILE,
    MODEL_FILE,
    RANDOM_STATE,
    REFERENCE_FILE,
    SCALER_FILE,
)
from .monitoring import build_reference
from .pipeline import apply_scaler, balance, build_model, fit_scaler, load_raw, split


def evaluate(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, proba)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": threshold,
        "precision": round(float(precision_score(y_true, pred)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(auc(recall, precision)), 4),
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }


def pick_examples(X_test_raw, y_test, proba, threshold):
    """Real test-set transactions for the demo page.

    Uses the same sample as the dissertation's dashboard (every test fraud
    plus 500 random legitimate transactions) and the same three quick picks.
    """
    fraud_idx = y_test[y_test == 1].index
    legit_idx = y_test[y_test == 0].sample(n=500, random_state=RANDOM_STATE).index
    sample_idx = fraud_idx.union(legit_idx)
    pos = {idx: i for i, idx in enumerate(y_test.index)}
    p = np.array([proba[pos[i]] for i in sample_idx])
    y = y_test.loc[sample_idx].to_numpy()
    flagged = p >= threshold

    tp = np.where((y == 1) & flagged)[0]
    fn = np.where((y == 1) & ~flagged)[0]
    legit = np.where(y == 0)[0]
    rng = np.random.default_rng(RANDOM_STATE)
    chosen = [
        ("best_catch", "Fraud the model caught with high confidence", tp[np.argmax(p[tp])]),
        ("missed_fraud", "Fraud the model missed", fn[np.argmin(p[fn])]),
        ("clear_legit", "A clearly legitimate transaction", legit[np.argmin(p[legit])]),
        ("borderline", "Fraud close to the decision threshold", tp[np.argmin(p[tp])]),
    ]
    chosen += [("random_legit", "A random legitimate transaction", i) for i in rng.choice(legit, 2, replace=False)]

    examples = []
    for key, label, i in chosen:
        idx = sample_idx[i]
        examples.append(
            {
                "id": f"{key}-{idx}",
                "label": label,
                "actual": "fraud" if int(y[i]) == 1 else "legitimate",
                "transaction": {f: float(X_test_raw.loc[idx, f]) for f in FEATURES},
            }
        )
    return examples


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Path to the Kaggle creditcard.csv file")
    parser.add_argument("--out", default=str(ARTIFACTS_DIR), help="Folder to write artifacts to")
    parser.add_argument("--reference-model", help="Optional model to compare predictions with")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("Loading data...")
    df = load_raw(args.data)
    s = split(df)
    scaler = fit_scaler(s.X_train)
    X_train_scaled = apply_scaler(s.X_train, scaler)
    X_test_scaled = apply_scaler(s.X_test, scaler)
    X_bal, y_bal = balance(X_train_scaled, s.y_train)
    print(f"Train {len(s.X_train)} rows -> {len(X_bal)} after SMOTE; test {len(s.X_test)} rows")

    print("Training Random Forest...")
    model = build_model()
    model.fit(X_bal, y_bal)
    model.n_jobs = 1  # serve one request at a time without spawning threads

    proba = model.predict_proba(X_test_scaled)[:, 1]
    metrics = evaluate(s.y_test, proba, DEFAULT_THRESHOLD)
    print("Test metrics:", json.dumps(metrics))

    reproducibility = None
    if args.reference_model:
        ref = joblib.load(args.reference_model)
        ref_proba = ref.predict_proba(X_test_scaled)[:, 1]
        reproducibility = {
            "identical_predictions": bool(np.array_equal(ref_proba >= 0.5, proba >= 0.5)),
            "max_probability_difference": float(np.max(np.abs(ref_proba - proba))),
        }
        print("Compared with reference model:", reproducibility)

    joblib.dump(model, out / MODEL_FILE, compress=3)
    joblib.dump(scaler, out / SCALER_FILE)
    (out / REFERENCE_FILE).write_text(json.dumps(build_reference(s.X_train, FEATURES)))
    (out / EXAMPLES_FILE).write_text(json.dumps(pick_examples(s.X_test, s.y_test, proba, DEFAULT_THRESHOLD), indent=2))
    metadata = {
        "model_version": f"rf-smote-{__version__}",
        "model_type": "RandomForestClassifier(n_estimators=100) trained on SMOTE-balanced data",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features": FEATURES,
        "train_rows": len(s.X_train),
        "train_rows_after_smote": len(X_bal),
        "test_rows": len(s.X_test),
        "test_frauds": int(s.y_test.sum()),
        "dataset_sha256": sha256(args.data),
        "test_metrics": metrics,
        "reproducibility_check": reproducibility,
        "python": platform.python_version(),
        "libraries": {p: version(p) for p in ["scikit-learn", "imbalanced-learn", "shap", "numpy", "pandas"]},
        "training_seconds": round(time.time() - t0, 1),
    }
    (out / METADATA_FILE).write_text(json.dumps(metadata, indent=2))
    print(f"Artifacts written to {out} in {metadata['training_seconds']}s")


if __name__ == "__main__":
    main()
