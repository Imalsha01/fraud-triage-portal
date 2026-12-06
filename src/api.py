from pathlib import Path
import uuid
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from db import init_db, insert_transaction_and_alert
from features import build_features
from score import determine_priority, generate_reason_codes

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.joblib"
DB_PATH = BASE_DIR / "data" / "triage.db"

app = FastAPI(
    title="Real-Time Fraud Scoring API",
    description="Scores incoming banking transactions and routes alerts to the SQLite triage queue.",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)
init_db(DB_PATH)


class TransactionRequest(BaseModel):
    step: int = 12
    type: str = "TRANSFER"
    amount: float
    nameOrig: str = "C1000001"
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str = "C2000002"
    oldbalanceDest: float = 0.0
    newbalanceDest: float = 0.0


@app.get("/health")
def health_check():
    return {"status": "online", "model_loaded": MODEL_PATH.exists()}


@app.post("/score")
def score_transaction(tx: TransactionRequest):
    tx_dict = tx.model_dump()
    tx_dict["tx_id"] = f"TX-LIVE-{uuid.uuid4().hex[:8].upper()}"

    df = pd.DataFrame([tx_dict])
    X = build_features(df)
    prob = float(model.predict_proba(X)[0, 1])
    risk_score = round(prob * 100, 2)
    priority = determine_priority(risk_score)
    reasons = generate_reason_codes(df.iloc[0], risk_score)

    # Route suspicious transactions (or log all for review) into triage DB
    insert_transaction_and_alert(
        tx=tx_dict,
        risk_score=risk_score,
        priority=priority,
        reason_codes=reasons,
        db_path=DB_PATH,
    )

    decision = "HOLD_FOR_TRIAGE" if risk_score >= 40 else "AUTO_APPROVED"

    return {
        "tx_id": tx_dict["tx_id"],
        "risk_score": risk_score,
        "priority": priority,
        "system_decision": decision,
        "reason_codes": reasons,
    }