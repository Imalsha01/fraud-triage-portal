from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from features import build_features

MODEL_PATH = Path("models/fraud_model.joblib")


def load_fraud_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python src/train.py` first."
        )
    return joblib.load(model_path)


def generate_reason_codes(row: pd.Series, risk_score: float) -> str:
    reasons = []

    tx_type = str(row.get("type", ""))
    amount = float(row.get("amount", 0.0))
    old_bal = float(row.get("oldbalanceOrg", 0.0))
    new_bal = float(row.get("newbalanceOrig", 0.0))
    step = int(row.get("step", 0))
    hour_of_day = step % 24

    if tx_type in {"TRANSFER", "CASH_OUT"}:
        reasons.append(f"High-risk channel ({tx_type})")

    if old_bal > 0 and new_bal == 0:
        reasons.append("Origin account balance drained to zero")

    if old_bal > 0 and (amount / (old_bal + 1.0)) >= 0.8:
        reasons.append("Transaction amount >= 80% of origin balance")

    if amount >= 200000:
        reasons.append(f"High transaction value ({amount:,.2f})")

    if hour_of_day < 6:
        reasons.append(f"Off-hours activity ({hour_of_day:02d}:00)")

    if not reasons and risk_score >= 50:
        reasons.append("Elevated behavioral pattern from ML model")
    elif not reasons:
        reasons.append("Normal transaction pattern")

    return " | ".join(reasons)


def determine_priority(risk_score: float) -> str:
    if risk_score >= 80:
        return "High"
    if risk_score >= 50:
        return "Medium"
    return "Low"


def score_transactions(df: pd.DataFrame, model=None) -> pd.DataFrame:
    if df.empty:
        out = df.copy()
        out["risk_score"] = []
        out["priority"] = []
        out["reason_codes"] = []
        return out

    if model is None:
        model = load_fraud_model()

    X = build_features(df)
    probabilities = model.predict_proba(X)[:, 1]
    risk_scores = np.round(probabilities * 100.0, 2)

    scored = df.copy()
    scored["risk_score"] = risk_scores
    scored["priority"] = [determine_priority(s) for s in risk_scores]
    scored["reason_codes"] = [
        generate_reason_codes(scored.iloc[idx], risk_scores[idx])
        for idx in range(len(scored))
    ]
    return scored


if __name__ == "__main__":
    sample_path = Path("data/sample_transactions.csv")
    if sample_path.exists():
        sample_df = pd.read_csv(sample_path).head(10).copy()
        sample_df["tx_id"] = [f"TX_{i+1:04d}" for i in range(len(sample_df))]
        result = score_transactions(sample_df)
        print(
            result[["tx_id", "type", "amount", "risk_score", "priority", "reason_codes"]].to_string(
                index=False
            )
        )
    else:
        print("data/sample_transactions.csv not found.")