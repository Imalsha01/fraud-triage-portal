from pathlib import Path
import pandas as pd
import streamlit as st

from db import (
    DB_PATH,
    fetch_alerts,
    fetch_audit_log,
    init_db,
    insert_transaction_and_alert,
    record_analyst_action,
)
from score import load_fraud_model, score_transactions

SAMPLE_PATH = Path("data/sample_transactions.csv")
LOGO_PATH = Path("assets/header_mark.png")

st.set_page_config(
    page_title="PaySim Transaction Triage Console",
    layout="wide",
)

init_db(DB_PATH)


@st.cache_resource
def load_model_cached():
    return load_fraud_model()


def ingest_sample_batch(batch_size: int = 25) -> int:
    if not SAMPLE_PATH.exists():
        st.error("Missing data/sample_transactions.csv. Run `python src/eda.py` first.")
        return 0

    df = pd.read_csv(SAMPLE_PATH)
    batch = df.sample(n=min(batch_size, len(df))).copy()
    batch["tx_id"] = [
        f"TX-{pd.Timestamp.now().strftime('%H%M%S%f')}-{i:03d}"
        for i in range(len(batch))
    ]

    model = load_model_cached()
    scored = score_transactions(batch, model=model)

    for _, row in scored.iterrows():
        insert_transaction_and_alert(
            tx=row.to_dict(),
            risk_score=float(row["risk_score"]),
            priority=str(row["priority"]),
            reason_codes=str(row["reason_codes"]),
            db_path=DB_PATH,
        )
    return len(scored)


# Header with optional custom image
h_left, h_right = st.columns([0.08, 0.92])
with h_left:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
with h_right:
    st.title("Transaction Anomaly & Fraud Triage Console")
    st.write(
        "Review flagged PaySim transactions, inspect risk drivers, and log analyst decisions "
        "with a persistent SQLite audit trail."
    )

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    batch_size = st.slider("Batch size to simulate", 10, 100, 25, step=5)
    if st.button("Simulate Transactions", type="primary", use_container_width=True):
        added = ingest_sample_batch(batch_size)
        if added:
            st.success(f"Added {added} scored transactions.")

    st.divider()
    min_score = st.slider("Min risk score", 0.0, 100.0, 0.0, step=1.0)
    status_filter = st.selectbox(
        "Status",
        ["All", "Open", "Approved", "Blocked", "Escalated"],
    )
    analyst_id = st.text_input("Reviewer ID", value="analyst_01")

alerts_df = fetch_alerts(status_filter=status_filter, db_path=DB_PATH)
if not alerts_df.empty:
    alerts_df = alerts_df[alerts_df["risk_score"] >= min_score]

# Summary metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Alerts Shown", len(alerts_df))
m2.metric("Open", int((alerts_df["status"] == "Open").sum()) if not alerts_df.empty else 0)
m3.metric("High Priority", int((alerts_df["priority"] == "High").sum()) if not alerts_df.empty else 0)
m4.metric("Mean Risk Score", f"{alerts_df['risk_score'].mean():.2f}" if not alerts_df.empty else "0.00")

# Simple chart by transaction type
if not alerts_df.empty:
    st.subheader("Average Risk Score by Transaction Type")
    type_summary = alerts_df.groupby("tx_type", as_index=False)["risk_score"].mean()
    st.bar_chart(type_summary.set_index("tx_type"))

# Queue + Review panel
q_col, d_col = st.columns([1.65, 1.0])

with q_col:
    st.subheader("Alert Queue")
    if alerts_df.empty:
        st.info("No transactions to show. Use **Simulate Transactions** on the left to load sample data.")
    else:
        display_cols = [
            "alert_id",
            "tx_id",
            "tx_type",
            "amount",
            "risk_score",
            "priority",
            "status",
            "reason_codes",
        ]
        st.dataframe(alerts_df[display_cols], use_container_width=True, hide_index=True)

with d_col:
    st.subheader("Case Review")
    if alerts_df.empty:
        st.caption("Select an alert once rows appear in the queue.")
    else:
        chosen_id = st.selectbox("Alert ID", alerts_df["alert_id"].tolist())
        row = alerts_df[alerts_df["alert_id"] == chosen_id].iloc[0]

        st.markdown(f"**Tx:** `{row['tx_id']}` ({row['tx_type']})")
        st.markdown(f"**Amount:** `{row['amount']:,.2f}`")
        st.markdown(f"**Risk Score:** `{row['risk_score']:.2f}` — **{row['priority']}**")
        st.markdown(f"**Status:** `{row['status']}`")
        st.markdown(f"**Drivers:** {row['reason_codes']}")

        note_text = st.text_input("Analyst note", placeholder="e.g. Verified customer transfer")

        c_app, c_blk, c_esc = st.columns(3)
        if c_app.button("Approve", use_container_width=True):
            record_analyst_action(int(chosen_id), "Approved", analyst_name=analyst_id, notes=note_text, db_path=DB_PATH)
            st.rerun()
        if c_blk.button("Block", use_container_width=True):
            record_analyst_action(int(chosen_id), "Blocked", analyst_name=analyst_id, notes=note_text, db_path=DB_PATH)
            st.rerun()
        if c_esc.button("Escalate", use_container_width=True):
            record_analyst_action(int(chosen_id), "Escalated", analyst_name=analyst_id, notes=note_text, db_path=DB_PATH)
            st.rerun()

# Audit trail
st.subheader("Audit Log")
audit_df = fetch_audit_log(db_path=DB_PATH)
if audit_df.empty:
    st.caption("No decisions logged yet.")
else:
    st.dataframe(audit_df, use_container_width=True, hide_index=True)