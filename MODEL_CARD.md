# Model card: rf-smote-1.0.0

## What it is
A Random Forest classifier (100 trees, scikit-learn) that estimates the probability that a
card transaction is fraudulent. Every prediction comes with a SHAP explanation: how much each
input feature pushed the probability up or down.

It comes from the final-year project *Evaluating Explainable Machine Learning Models for
Financial Fraud Detection* (BEng Computer Science, Anglia Ruskin University, 2026). In that
project it was compared with Logistic Regression and XGBoost, and it had the best
precision-recall balance (PR-AUC).

## Intended use
- A teaching and portfolio demonstration of serving an explainable model behind an API.
- The pattern (score, explain, monitor) carries over to real decision systems. **This model is
  not suitable for real payment decisions** (see Limitations).

## Training data
[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 card transactions made by European cardholders over two days in September 2013,
including 492 frauds (0.17%).
- `V1`–`V28` are PCA components released in place of the original features, which are
  confidential. They have no plain-language meaning.
- `Time` is the number of seconds since the first transaction in the dataset, and `Amount` is
  the transaction value.

## Training procedure
1. Stratified 80/20 train/test split (`random_state=42`).
2. `Amount` and `Time` standardised, with the scaler fitted on the training set only.
3. SMOTE oversampling applied to the **training set only**, so no synthetic rows leak into
   evaluation. This gives 454,902 balanced training rows.
4. `RandomForestClassifier(n_estimators=100, random_state=42)`.

`python -m fraud_api.train` reruns all of this from the raw CSV. It can also check that the
result matches an earlier model exactly (see `artifacts/metadata.json` →
`reproducibility_check`).

## Results (held-out test set: 56,962 transactions, 98 frauds, threshold 0.5)

| Metric | Value |
|---|---|
| Frauds caught (recall) | 82 of 98 (83.7%) |
| Precision | 84.5% (15 false alarms) |
| F1 | 0.841 |
| PR-AUC | 0.877 |
| ROC-AUC | 0.973 |

PR-AUC is the headline metric. With 0.17% fraud, a model that approves everything would still be
99.8% accurate, so accuracy is meaningless here.

## Explanations
SHAP `TreeExplainer` (exact Tree SHAP for tree ensembles). For every prediction:
`base probability + sum of all feature contributions = predicted probability`. The test suite
checks this property. The API returns the five largest contributions.

These explanations describe **the model's behaviour, not causes in the real world**. Because
`V1`–`V28` are anonymised, an explanation such as "V14 pushed this towards fraud" helps
auditing and debugging, but it can't be read out to a customer as a reason.

## Limitations and risks
- **Old, short, single-source data.** The data covers two days of European transactions from
  2013. Fraud patterns change quickly, so performance on today's traffic is unknown, and
  probably worse.
- **`Time` does not carry over to live use.** It counts seconds from the start of the 2013
  dataset, so a live system would have to replace it with a real feature (for example, hour of
  day).
- **Missed fraud.** 16 of 98 test frauds were approved. The demo includes the hardest of these on
  purpose, so you can see from the SHAP explanation why the model let it through. With only 16
  cases on anonymised features, no firm conclusion about a shared "blind spot" can be drawn.
- **Calibration.** SMOTE balancing inflates predicted probabilities compared with the real
  0.17% fraud rate. Treat the score as a ranking, not a literal probability.
- **Fairness.** The dataset contains no demographic attributes, so fairness across customer
  groups can't be measured. Real deployments must test this.
- **Threshold.** 0.5 is a default, not a business decision. The right threshold depends on the
  cost of a missed fraud compared with a false alarm. You can set it with `FRAUD_THRESHOLD`.

## Monitoring
`/monitoring` reports prediction volume, flag rate, latency, and per-feature input drift as the
Population Stability Index (PSI) over the last 500 requests, compared with the training data.
A PSI above 0.25 is reported as drift. A sustained change in flag rate or drift is a signal to
retrain or investigate.
