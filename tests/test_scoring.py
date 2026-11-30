from pathlib import Path
import pandas as pd

from db import fetch_alerts, fetch_audit_log, init_db, insert_transaction_and_alert, record_analyst_action
from features import FEATURE_COLUMNS, build_features
from score import determine_priority, generate_reason_codes


def test_build_features_columns_and_types():
    df = pd.DataFrame(
        [
            {
                "step": 25,
                "type": "TRANSFER",
                "amount": 50000.0,
                "oldbalanceOrg": 50000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 1000.0,
                "newbalanceDest": 51000.0,
            }
        ]
    )
    X = build_features(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 1
    assert X.loc[0, "orig_balance_diff"] == 50000.0
    assert X.loc[0, "orig_zero_after_tx"] == 1
    assert X.loc[0, "hour_of_day"] == 1


def test_priority_and_reason_codes():
    assert determine_priority(85.0) == "High"
    assert determine_priority(60.0) == "Medium"
    assert determine_priority(10.0) == "Low"

    row = pd.Series(
        {
            "step": 3,
            "type": "CASH_OUT",
            "amount": 250000.0,
            "oldbalanceOrg": 250000.0,
            "newbalanceOrig": 0.0,
        }
    )
    reasons = generate_reason_codes(row, risk_score=90.0)
    assert "High-risk channel (CASH_OUT)" in reasons
    assert "Origin account balance drained to zero" in reasons


def test_db_insert_and_audit_trail(tmp_path: Path):
    db_file = tmp_path / "test_triage.db"
    init_db(db_file)

    tx = {
        "tx_id": "TX-TEST-001",
        "step": 10,
        "type": "TRANSFER",
        "amount": 120000.0,
        "nameOrig": "C123",
        "oldbalanceOrg": 120000.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C456",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 120000.0,
    }
    insert_transaction_and_alert(
        tx=tx,
        risk_score=88.5,
        priority="High",
        reason_codes="High-risk channel (TRANSFER) | Origin account balance drained to zero",
        db_path=db_file,
    )

    alerts = fetch_alerts(status_filter="Open", db_path=db_file)
    assert len(alerts) == 1
    alert_id = int(alerts.loc[0, "alert_id"])

    record_analyst_action(
        alert_id=alert_id,
        decision="Blocked",
        analyst_name="analyst_01",
        notes="Confirmed account drain",
        db_path=db_file,
    )

    updated_alerts = fetch_alerts(status_filter="Blocked", db_path=db_file)
    assert len(updated_alerts) == 1

    audit = fetch_audit_log(db_path=db_file)
    assert len(audit) == 1
    assert audit.loc[0, "decision"] == "Blocked"