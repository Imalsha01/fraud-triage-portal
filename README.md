# fraud-triage-portal
End-to-end banking transaction anomaly detection and fraud alert triage web portal with ML risk scoring, SQL audit logging, and interactive analyst review.

# Transaction Anomaly & Fraud Triage Portal

An end-to-end fraud detection and analyst triage workflow built on the **PaySim Mobile Money** dataset. The system trains a gradient-boosted classifier, computes 0–100 risk scores with human-readable reason codes, stores transactions and alerts in SQLite, and provides a Streamlit console for reviewing alerts and logging analyst decisions.

## Key Dataset Insights (PaySim)
- **Dataset size:** 1,048,575 rows and 11 columns with zero missing values.
- **Class imbalance:** 1,142 fraud transactions (~0.1089%) vs. 1,047,433 normal transactions.
- **High-risk channels:** Fraud occurs primarily in `TRANSFER` and `CASH_OUT` transactions.

## Model & Evaluation
- **Model:** `HistGradientBoostingClassifier` (`class_weight="balanced"`) trained on an 80/20 stratified split using engineered balance-change, balance-drain, ratio, time-of-day, and transaction-type features.
- **Test Set Metrics:**
  - **Recall (Fraud):** `0.9825`
  - **Precision (Fraud):** `0.5642`
  - **F1-Score (Fraud):** `0.7168`
  - **PR-AUC (AP):** `0.9297`

Because flagged alerts carry a trade-off between high recall and false positives, analysts use the triage queue to inspect risk drivers and record decisions (`Approve`, `Block`, `Escalate`) in an audit trail (`analyst_actions` table in `data/triage.db`).

## Project Structure
- `src/eda.py` — Exploratory data analysis and sample transaction export (`data/sample_transactions.csv`).
- `src/features.py` — Feature engineering pipeline (`build_features`).
- `src/train.py` — Model training, evaluation, and model export (`models/fraud_model.joblib`).
- `src/db.py` — SQLite schema (`transactions`, `alerts`, `analyst_actions`) and audit logging helpers.
- `src/score.py` — Risk score calculation, priority assignment, and reason code generation.
- `src/app.py` — Streamlit triage console for batch simulation, filtering, case review, and audit logs.
- `tests/test_scoring.py` — Unit tests for features, scoring helpers, and SQLite audit logging.

## Running Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt