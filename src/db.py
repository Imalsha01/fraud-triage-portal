from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import pandas as pd

DB_PATH = Path("data/triage.db")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                tx_id TEXT PRIMARY KEY,
                step INTEGER NOT NULL,
                tx_type TEXT NOT NULL,
                amount REAL NOT NULL,
                name_orig TEXT NOT NULL,
                oldbalance_org REAL NOT NULL,
                newbalance_orig REAL NOT NULL,
                name_dest TEXT NOT NULL,
                oldbalance_dest REAL NOT NULL,
                newbalance_dest REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_id TEXT NOT NULL UNIQUE,
                risk_score REAL NOT NULL,
                priority TEXT NOT NULL,
                reason_codes TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (tx_id) REFERENCES transactions(tx_id)
            );

            CREATE TABLE IF NOT EXISTS analyst_actions (
                action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id INTEGER NOT NULL,
                analyst_name TEXT NOT NULL,
                decision TEXT NOT NULL,
                notes TEXT,
                acted_at TEXT NOT NULL,
                FOREIGN KEY (alert_id) REFERENCES alerts(alert_id)
            );
            """
        )


def insert_transaction_and_alert(
    tx: dict,
    risk_score: float,
    priority: str,
    reason_codes: str,
    db_path: Path = DB_PATH,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO transactions (
                tx_id, step, tx_type, amount, name_orig,
                oldbalance_org, newbalance_orig, name_dest,
                oldbalance_dest, newbalance_dest, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tx["tx_id"],
                int(tx["step"]),
                tx["type"],
                float(tx["amount"]),
                tx["nameOrig"],
                float(tx["oldbalanceOrg"]),
                float(tx["newbalanceOrig"]),
                tx["nameDest"],
                float(tx["oldbalanceDest"]),
                float(tx["newbalanceDest"]),
                now,
            ),
        )

        conn.execute(
            """
            INSERT OR IGNORE INTO alerts (
                tx_id, risk_score, priority, reason_codes, status, updated_at
            ) VALUES (?, ?, ?, ?, 'Open', ?)
            """,
            (tx["tx_id"], float(risk_score), priority, reason_codes, now),
        )


def fetch_alerts(status_filter: str = "All", db_path: Path = DB_PATH) -> pd.DataFrame:
    query = """
        SELECT
            a.alert_id,
            a.tx_id,
            t.tx_type,
            t.amount,
            t.name_orig,
            t.oldbalance_org,
            t.newbalance_orig,
            t.name_dest,
            a.risk_score,
            a.priority,
            a.reason_codes,
            a.status,
            a.updated_at
        FROM alerts a
        JOIN transactions t ON a.tx_id = t.tx_id
    """
    params = []
    if status_filter != "All":
        query += " WHERE a.status = ?"
        params.append(status_filter)

    query += " ORDER BY a.risk_score DESC, a.alert_id DESC"

    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def record_analyst_action(
    alert_id: int,
    decision: str,
    analyst_name: str = "Fraud_Analyst_01",
    notes: str = "",
    db_path: Path = DB_PATH,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE alerts
            SET status = ?, updated_at = ?
            WHERE alert_id = ?
            """,
            (decision, now, int(alert_id)),
        )
        conn.execute(
            """
            INSERT INTO analyst_actions (
                alert_id, analyst_name, decision, notes, acted_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (int(alert_id), analyst_name, decision, notes, now),
        )


def fetch_audit_log(db_path: Path = DB_PATH) -> pd.DataFrame:
    query = """
        SELECT
            act.action_id,
            act.alert_id,
            al.tx_id,
            act.analyst_name,
            act.decision,
            act.notes,
            act.acted_at
        FROM analyst_actions act
        JOIN alerts al ON act.alert_id = al.alert_id
        ORDER BY act.action_id DESC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn)


if __name__ == "__main__":
    init_db()
    print(f"Database initialized successfully at {DB_PATH}")

def send_customer_verification_prompt(
    alert_id: int,
    analyst_name: str = "analyst_01",
    channel: str = "SMS / Push",
    db_path: Path | str | None = None,
) -> str:
    """Marks an alert as Pending Customer Verification using the existing audit logger."""
    notes = f"Sent simulated {channel} verification prompt to customer."
    record_analyst_action(
        alert_id=alert_id,
        decision="Pending Customer Verification",
        analyst_name=analyst_name,
        notes=notes,
        db_path=db_path,
    )
    return "Pending Customer Verification"


def record_customer_verification_reply(
    alert_id: int,
    confirmed_by_customer: bool,
    analyst_name: str = "analyst_01",
    db_path: Path | str | None = None,
) -> str:
    """Applies customer YES/NO reply: YES -> Approved, NO -> Blocked (fraud/scam)."""
    decision = "Approved" if confirmed_by_customer else "Blocked"
    reply_label = "YES (Authorized by Customer)" if confirmed_by_customer else "NO (Denied / Scam Reported)"
    notes = f"Simulated customer reply: {reply_label}."
    record_analyst_action(
        alert_id=alert_id,
        decision=decision,
        analyst_name=analyst_name,
        notes=notes,
        db_path=db_path,
    )
    return decision    