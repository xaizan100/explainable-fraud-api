# Design notes

Why the service is built the way it is.

## Request flow
```
JSON request ──> Pydantic validation ──> scale Amount & Time ──> Random Forest ──> probability
                 (422 if bad input)      (same function as          │
                                          training)                 ├──> SHAP TreeExplainer ──> top 5 reasons
                                                                    └──> Monitor (drift, latency, flag rate)
```
`schemas.py` (validation) → `api.py` (HTTP) → `service.py` (logic) →
`pipeline.py` / `explain.py` / `monitoring.py`

## Decisions

**FastAPI.** It validates requests from type hints and generates interactive OpenAPI docs at
`/docs`. It is also the most common choice for serving ML models from Python.

**Web layer separate from model logic.** `service.py` knows nothing about HTTP, so the model
logic is tested directly and the web framework could be swapped without touching it.

**One preprocessing function for training and serving.** Only `Amount` and `Time` were scaled
in training. If the live service prepared inputs differently (training/serving skew), its
predictions would be quietly wrong. Both paths call `pipeline.apply_scaler`, and the API accepts
raw values.

**The SHAP explainer is rebuilt at start-up.** Pickled explainers often fail to load after a
library upgrade. `TreeExplainer` needs only the model, so rebuilding it is cheap and safer.

**Exact library versions are pinned.** A pickled scikit-learn model is only guaranteed to load
with the version that saved it.

**The model is committed; the dataset is not.** The service, Docker image and CI must run
without the 144 MB dataset. The dataset has its own licence on Kaggle, and it is over GitHub's
100 MB file limit.

**Reproducibility is checked, not assumed.** `train.py --reference-model` compares the new
model's predictions with the original research model's. They are identical (largest probability
difference 0.0). A test pins the headline result: 82 of 98 frauds caught at 84.5% precision.

**Explanations are on by default for single requests, off for batches.** SHAP costs more than
the prediction itself. Single requests usually come from a person who wants reasons; batch
callers usually want scores.

**The batch size is capped at 100.** This stops one huge request from blocking the service, and
the limit appears in the API docs.

**Monitoring uses PSI over a rolling window.** Each feature is binned by training-data deciles,
and recent requests are compared with them. Above 0.25 is reported as drift. The numbers are
held in memory, which is fine for one instance; a production setup would export them to
Prometheus.

**The demo site is static.** GitHub Pages can't run Python, so
`scripts/build_static_demo.py` runs the real served model over held-out transactions and saves
its outputs. The page shows exactly what the API returns for them.

## Model choices

**Random Forest rather than XGBoost.** In the original comparison it had the best PR-AUC
(0.877 against 0.866) and much higher precision at the default threshold (84.5% against 68.3%),
with similar recall.

**PR-AUC rather than accuracy.** Only 0.17% of transactions are fraud, so a model that approves
everything is 99.8% accurate and useless.

**SMOTE on the training set only.** Synthetic examples created before the split would leak test
information into training.

**Scores are a ranking, not calibrated probabilities.** Training on balanced data inflates the
scores. Proper probabilities would need calibration (for example, Platt scaling on unbalanced
validation data).

## What would change for real use
Recent data with meaningful features, a threshold chosen from the cost of missed fraud against
false alarms, probability calibration, fairness testing across customer groups, authentication
and rate limiting, a model registry with versioned rollouts, and a human review queue for
flagged transactions.

## Performance
About 160 ms per explained prediction on a laptop (median). Nearly all of it is SHAP, because
the forest's trees are deep and unpruned. Explaining only flagged transactions, or limiting
tree depth, would cut this sharply.
