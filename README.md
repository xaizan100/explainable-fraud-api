# Explainable Fraud Detection API

![CI](../../actions/workflows/ci.yml/badge.svg)

A production-style web service that scores card transactions for fraud and **explains every
decision** with SHAP. It's built from my final-year research project on explainable machine
learning, and turns that research model into something another system can actually call.

```
POST /predict  ->  { "fraud_probability": 1.0, "decision": "flag_for_review",
                     "explanation": { "top_reasons": [ { "feature": "V14", "contribution": +0.151 }, ... ] } }
```

**[Live demo â†’](https://xaizan100.github.io/explainable-fraud-api/)** Browse real test transactions,
see why each was flagged or approved, and move the decision threshold.
Â· **API docs:** `/docs` on any running instance Â· **[Design notes](docs/DESIGN.md)** Â· **[Model card](MODEL_CARD.md)**

## Highlights
- **Reproducible:** one command rebuilds the model from raw data. It is checked to make
  *identical* predictions to the dissertation model: 82 of 98 frauds caught at 84.5% precision.
- **Explainable:** each prediction returns its five strongest SHAP reasons and a plain-English
  summary. A test checks that the SHAP values add up exactly to the prediction.
- **Safe input handling:** Pydantic validation rejects missing, extra, non-numeric and negative
  values (HTTP 422). Training and serving share one preprocessing function, so the live service
  can't prepare data differently from training.
- **Monitored:** `/monitoring` reports request volume, flag rate, p50/p95 latency and
  per-feature input drift (Population Stability Index, PSI).
- **Shippable:** pinned dependencies, a small Docker image running as a non-root user with a
  health check, and GitHub Actions that run linting, 27 tests and a container smoke test.
- **Honest:** the [model card](MODEL_CARD.md) covers limitations. The demo deliberately
  includes a fraud the model misses.

## Architecture
```
            â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ src/fraud_api â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
request â”€â”€> â”‚ api.py      HTTP routes, OpenAPI docs   â”‚
            â”‚ schemas.py  validation (Pydantic)       â”‚
            â”‚ service.py  load artifacts, score â”€â”€â”€â”€â”€â”€â”¼â”€â”€> pipeline.py  scaling (shared with training)
            â”‚                                  â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€> explain.py   SHAP TreeExplainer
            â”‚                                  â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€> monitoring.py drift (PSI), latency
            â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
train.py: raw CSV -> split -> scale -> SMOTE -> Random Forest -> artifacts/
```

## Endpoints
| Method | Path | What it does |
|---|---|---|
| `POST` | `/predict` | Score one transaction, with SHAP reasons (`?explain=false` to skip them) |
| `POST` | `/predict/batch` | Score up to 100 transactions |
| `GET` | `/examples` | Real held-out test transactions to try |
| `GET` | `/model` | Model version, training details, test metrics |
| `GET` | `/monitoring` | Live stats and input drift |
| `GET` | `/health` | Liveness check |
| `GET` | `/` | Interactive demo page |

## Run it

**Docker**
```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
# open http://localhost:8000
```

**Locally (Python 3.13)**
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -e .
uvicorn fraud_api.api:app --reload
pytest
```

**Retrain from scratch:** download `creditcard.csv` from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`, then:
```bash
python -m fraud_api.train --data data/creditcard.csv
```
Training takes about 4 minutes on a laptop. It writes the model, scaler, drift reference and
demo examples to `artifacts/`.

## Results
Held-out test set: 56,962 transactions, 98 frauds, threshold 0.5.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 5.8% | 91.8% | 0.109 | 0.770 |
| XGBoost | 68.3% | 85.7% | 0.760 | 0.866 |
| **Random Forest + SMOTE (served)** | **84.5%** | **83.7%** | **0.841** | **0.877** |

The comparison comes from the original research. Only the best model is rebuilt and served here.

## Design notes
- The SHAP explainer is rebuilt from the model at start-up rather than loaded from a pickle,
  which avoids library-version breakage.
- The 144 MB dataset isn't in the repo, because of its licence and GitHub's file limits. The
  4.5 MB trained model is committed so the service and CI run without it.
- Monitoring is held in memory, so it resets on restart. That's fine for a single-instance
  demo; production would export to Prometheus.

More in [docs/DESIGN.md](docs/DESIGN.md). See [MODEL_CARD.md](MODEL_CARD.md) for data,
limitations and intended use.

## Live demo site
`site/` is a static page deployed to GitHub Pages by `.github/workflows/pages.yml`. Its data
comes from the real model:
```bash
python scripts/build_static_demo.py --data data/creditcard.csv
```

## Background
Built by Faizan Ahmad as a follow-on to the BEng Computer Science final-year project
*Evaluating Explainable Machine Learning Models for Financial Fraud Detection* (Anglia Ruskin
University, 2026).
