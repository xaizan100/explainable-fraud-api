# Interview prep: Explainable Fraud Detection API

Read this before you link the repo anywhere. You should be able to answer every question
below in your own words, without notes.

## The 30-second pitch
"For my dissertation I compared three fraud models and used SHAP to explain their decisions.
Afterwards I turned the best one into a production-style service: a FastAPI app that scores a
transaction and returns the top reasons behind the decision. The model is rebuilt from raw data
by one script, which I checked reproduces my dissertation's numbers exactly. It has 24 tests, it
runs in Docker, CI tests every change, and it monitors its own inputs for drift. The demo page
lets you score real test transactions, including one the model gets wrong."

## How a request flows (be able to draw this)
```
JSON request ──> Pydantic validation ──> scale Amount & Time ──> Random Forest ──> probability
                 (422 if bad input)      (same function as         │
                                          training)                └──> SHAP TreeExplainer ──> top 5 reasons
                                                                   └──> Monitor (drift, latency, flag rate)
```
Files: `schemas.py` (validation) → `api.py` (HTTP) → `service.py` (logic) →
`pipeline.py` / `explain.py` / `monitoring.py`.

## Design decisions and why

**Why FastAPI?** It validates requests from type hints, generates interactive docs at `/docs`,
and is the most common Python choice for ML serving. Flask would need extra libraries for
validation and docs.

**Why are web code and model logic separate (`api.py` vs `service.py`)?** The model logic can be
tested without HTTP, and the web framework could be swapped without touching it.

**What is training/serving skew, and how did you prevent it?** It's when the live system
prepares data differently from training, so predictions are quietly wrong. Only `Amount` and
`Time` were scaled in training. Both training and serving call the same `apply_scaler`
function, and the API accepts raw values.

**Why rebuild the SHAP explainer at start-up instead of loading the saved one?** Pickled
explainers often break when library versions change. TreeExplainer needs only the model, so
rebuilding it is cheap and safer.

**Why pin exact library versions?** A pickled scikit-learn model is only guaranteed to load
with the version that saved it. Unpinned versions could break the service on the next deploy.

**Why are the model files committed, but not the dataset?** The service has to run without the
144 MB dataset (and Docker and CI need the model). The dataset has its own licence on Kaggle,
and it is larger than GitHub's 100 MB file limit.

**How do you know the new model is the same as the dissertation's?** `train.py
--reference-model` compares predictions with the original `best_model.pkl`. There is also a
test asserting 82 of 98 frauds caught at 84.5% precision.

**Why does `/predict` explain by default, but `/predict/batch` doesn't?** SHAP costs more than
the prediction itself. Batch callers usually want scores. Single requests are usually from a
person who wants the reasons.

**Why is the batch size capped at 100?** It protects the service from one huge request blocking
everyone else, and the cap shows up in the docs.

## Questions you will probably get

**"Why Random Forest over XGBoost?"** It had the best PR-AUC (0.877 against 0.866) and much
higher precision at the same threshold (84.5% against 68.3%), with similar recall. On data this
imbalanced, PR-AUC is the honest metric.

**"Why not accuracy?"** Only 0.17% of transactions are fraud, so "approve everything" scores
99.8% accuracy and catches nothing.

**"What does SMOTE do, and what's the trap?"** It creates synthetic fraud examples between real
ones, to balance the classes. The trap is applying it before the train/test split, because
synthetic rows built from test data leak into training. I applied it to the training set only.

**"Is 0.91 really a 91% chance of fraud?"** No. Because of SMOTE, the model was trained as if
fraud were 50% of transactions, so scores are inflated. It's a ranking. Proper probabilities
would need calibration, for example Platt scaling on unbalanced validation data.

**"What does a SHAP value mean?"** Each feature's share of the gap between the average
prediction and this prediction. The shares add up exactly, and a test checks this.

**"What is PSI?"** The Population Stability Index compares how recent inputs are spread across
bins with how training data was spread. Above 0.25 means significant drift, a sign that the
model may be out of date.

**"How would you scale this?"** Run several container replicas behind a load balancer, since
the service is stateless apart from monitoring. Move monitoring to Prometheus and Grafana, cache
the model load, and run SHAP asynchronously or only for flagged transactions.

**"What would you change for a real bank?"** Recent data, real features (not PCA), a threshold
chosen from the cost of missed fraud against false alarms, probability calibration, fairness
testing, authentication and rate limiting on the API, model versioning with a registry, and a
human review queue for flagged transactions.

**"What was the hardest part?"** (Answer this honestly yourself. A good answer names one
specific problem, what you tried, and what you learned.)

## Numbers to remember
- 284,807 transactions, 492 frauds (0.17%); test set 56,962 transactions with 98 frauds
- 82 of 98 caught (83.7% recall), 84.5% precision, PR-AUC 0.877
- About 160 ms per explained prediction on a laptop (median; most of it is SHAP, because the
  trees are unpruned and deep)
- 24 automated tests; predictions identical to the dissertation model (largest probability
  difference 0.0)
