from pathlib import Path
import time
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from db import (
    DB_PATH,
    fetch_alerts,
    fetch_audit_log,
    init_db,
    insert_transaction_and_alert,
    record_analyst_action,
    record_customer_verification_reply,
    send_customer_verification_prompt,
)
from score import load_fraud_model, score_transactions

SAMPLE_PATH = Path("data/sample_transactions.csv")
LOGO_PATH = Path("assets/header_mark.png")
API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Banking Transaction Anomaly & Fraud Triage Console",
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


def priority_badge(priority: str) -> str:
    p = str(priority).lower()
    if p == "high":
        return "🔴 **HIGH PRIORITY**"
    if p == "medium":
        return "🟠 **MEDIUM PRIORITY**"
    return "🟢 **LOW PRIORITY**"


# Header with optional custom image
h_left, h_right = st.columns([0.08, 0.92])
with h_left:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
with h_right:
    st.title("Transaction Anomaly & Fraud Triage Console")
    st.caption(
        "Human-in-the-loop banking fraud operations workspace — real-time FastAPI risk scoring, "
        "explainable reason codes, step-up customer verification, compliance note enforcement, and SQLite audit logging."
    )

# Sidebar controls
with st.sidebar:
    st.header("Operations Controls")
    batch_size = st.slider("Batch size to simulate", 10, 100, 25, step=5)
    if st.button("Simulate Transactions", type="primary", use_container_width=True):
        added = ingest_sample_batch(batch_size)
        if added:
            st.success(f"Added {added} scored transactions.")
            st.rerun()

    st.divider()
    min_score = st.slider("Min risk score", 0.0, 100.0, 0.0, step=1.0)
    status_filter = st.selectbox(
        "Status",
        ["All", "Open", "Pending Customer Verification", "Approved", "Blocked", "Escalated"],
    )
    analyst_id = st.text_input("Reviewer ID", value="analyst_01")

    st.divider()
    auto_refresh = st.toggle("Live Auto-Refresh (5s)", value=False)
    if st.button("Refresh Now", use_container_width=True):
        st.rerun()

alerts_df = fetch_alerts(status_filter=status_filter, db_path=DB_PATH)
if not alerts_df.empty:
    alerts_df = alerts_df[alerts_df["risk_score"] >= min_score]

# Top KPI summary bar
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Alerts Shown", len(alerts_df))
m2.metric("Open Queue", int((alerts_df["status"] == "Open").sum()) if not alerts_df.empty else 0)
m3.metric("High Priority", int((alerts_df["priority"] == "High").sum()) if not alerts_df.empty else 0)
m4.metric("Blocked", int((alerts_df["status"] == "Blocked").sum()) if not alerts_df.empty else 0)
m5.metric("Mean Risk Score", f"{alerts_df['risk_score'].mean():.2f}" if not alerts_df.empty else "0.00")

tab_queue, tab_sim, tab_gov = st.tabs([
    "🚨 Live Triage Queue",
    "📱 Live API Simulator",
    "📊 Model Governance & Limitations",
])

# ---------------------------------------------------------------------------
# TAB 1: Analyst Triage Queue + Case Review + Audit Log
# ---------------------------------------------------------------------------
with tab_queue:
    q_col, d_col = st.columns([1.65, 1.0])

    with q_col:
        st.subheader("Alert Queue")
        if alerts_df.empty:
            st.info("No transactions match the current filter. Use **Simulate Transactions** or **Live API Simulator**.")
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
            available_cols = [c for c in display_cols if c in alerts_df.columns]
            st.dataframe(alerts_df[available_cols], use_container_width=True, hide_index=True)

    with d_col:
        st.subheader("Case Review & Decision")
        if alerts_df.empty:
            st.caption("Select an alert once rows appear in the queue.")
        else:
            chosen_id = st.selectbox("Alert ID", alerts_df["alert_id"].tolist())
            row = alerts_df[alerts_df["alert_id"] == chosen_id].iloc[0]
            chosen_tx_id = str(row["tx_id"])

            st.markdown(priority_badge(row["priority"]))
            st.markdown(f"**Tx ID:** `{chosen_tx_id}`  |  **Channel:** `{row['tx_type']}`")
            st.markdown(f"**Amount:** `{row['amount']:,.2f}`  |  **Status:** `{row['status']}`")

            score_val = float(row["risk_score"])
            st.progress(min(max(score_val / 100.0, 0.0), 1.0), text=f"Risk Score: {score_val:.2f} / 100")

            if "oldbalance_org" in row and pd.notna(row["oldbalance_org"]) and float(row["oldbalance_org"]) > 0:
                drain_pct = min(max((float(row["amount"]) / float(row["oldbalance_org"])) * 100.0, 0.0), 100.0)
                st.caption(f"Estimated Origin Balance Drain Ratio: **{drain_pct:.1f}%**")

            st.markdown("**Explainable Risk Drivers:**")
            st.warning(str(row["reason_codes"]))

            with st.expander("📲 Simulated Customer Step-Up Verification (SMS / Push Check)", expanded=False):
                st.caption(
                    "Verify with the customer via registered SMS/Push before finalizing a block or approval."
                )
                st.info(
                    f"Outgoing Prompt: *\"Did you authorize `{chosen_tx_id}` ({row['tx_type']} "
                    f"of {float(row['amount']):,.2f})? Reply YES if authorized or NO if scam.\"*",
                )

                v1, v2, v3 = st.columns(3)
                if v1.button("Send SMS/Push", key=f"ver_send_{chosen_id}", use_container_width=True):
                    send_customer_verification_prompt(
                        alert_id=int(chosen_id),
                        analyst_name=analyst_id.strip() or "analyst_01",
                        db_path=DB_PATH,
                    )
                    st.success("Marked as Pending Customer Verification & logged to audit trail.")
                    st.rerun()

                if v2.button("Reply: YES", key=f"ver_yes_{chosen_id}", use_container_width=True):
                    record_customer_verification_reply(
                        alert_id=int(chosen_id),
                        confirmed_by_customer=True,
                        analyst_name=analyst_id.strip() or "analyst_01",
                        db_path=DB_PATH,
                    )
                    st.success("Customer confirmed YES -> Alert Approved & logged.")
                    st.rerun()

                if v3.button("Reply: NO (Scam)", key=f"ver_no_{chosen_id}", use_container_width=True):
                    record_customer_verification_reply(
                        alert_id=int(chosen_id),
                        confirmed_by_customer=False,
                        analyst_name=analyst_id.strip() or "analyst_01",
                        db_path=DB_PATH,
                    )
                    st.warning("Customer denied (NO) -> Alert Blocked & logged.")
                    st.rerun()

            note_text = st.text_input(
                "Analyst Note (Required for Block / Escalate)",
                placeholder="e.g. Confirmed account drain attempt; placed hold & called customer",
            )

            c_app, c_blk, c_esc = st.columns(3)
            if c_app.button("Approve", use_container_width=True):
                record_analyst_action(
                    int(chosen_id),
                    "Approved",
                    analyst_name=analyst_id,
                    notes=note_text.strip() or "Approved after analyst review",
                    db_path=DB_PATH,
                )
                st.rerun()

            if c_blk.button("Block", type="primary", use_container_width=True):
                if not note_text.strip():
                    st.error("Compliance rule: Please enter an analyst note before blocking a transaction.")
                else:
                    record_analyst_action(
                        int(chosen_id),
                        "Blocked",
                        analyst_name=analyst_id,
                        notes=note_text.strip(),
                        db_path=DB_PATH,
                    )
                    st.rerun()

            if c_esc.button("Escalate", use_container_width=True):
                if not note_text.strip():
                    st.error("Compliance rule: Please enter a reason before escalating to senior risk/FIU.")
                else:
                    record_analyst_action(
                        int(chosen_id),
                        "Escalated",
                        analyst_name=analyst_id,
                        notes=note_text.strip(),
                        db_path=DB_PATH,
                    )
                    st.rerun()

    st.divider()
    st.subheader("Regulatory & Operational Audit Log")
    audit_df = fetch_audit_log(db_path=DB_PATH)
    if audit_df.empty:
        st.caption("No analyst decisions logged yet.")
    else:
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 2: Live Mobile Banking Simulator (Calls FastAPI POST /score)
# ---------------------------------------------------------------------------
with tab_sim:
    st.subheader("Simulate Real-Time Core / Mobile Banking Transaction (`POST /score`)")
    st.caption(
        "Send a live transaction payload to the FastAPI scoring service and inspect how it is scored, "
        "routed, and persisted into the triage database."
    )

    col_form, col_res = st.columns([1.1, 1.0])

    with col_form:
        with st.form("live_tx_form"):
            tx_type = st.selectbox(
                "Transaction Channel",
                ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
                index=0,
            )
            step_val = st.number_input("Simulation Hour (step)", min_value=1, value=14, step=1)
            amount_val = st.number_input("Transaction Amount", min_value=1.0, value=450000.0, step=1000.0)
            old_bal_org = st.number_input("Origin Old Balance", min_value=0.0, value=450000.0, step=1000.0)
            new_bal_org = st.number_input("Origin New Balance", min_value=0.0, value=0.0, step=1000.0)
            old_bal_dest = st.number_input("Destination Old Balance", min_value=0.0, value=0.0, step=1000.0)
            new_bal_dest = st.number_input("Destination New Balance", min_value=0.0, value=450000.0, step=1000.0)

            submitted = st.form_submit_button("Send Live Transaction to API", type="primary", use_container_width=True)

    with col_res:
        st.markdown("**API Scoring Response**")
        if submitted:
            payload = {
                "step": int(step_val),
                "type": tx_type,
                "amount": float(amount_val),
                "nameOrig": "C8829104",
                "oldbalanceOrg": float(old_bal_org),
                "newbalanceOrig": float(new_bal_org),
                "nameDest": "C9910234",
                "oldbalanceDest": float(old_bal_dest),
                "newbalanceDest": float(new_bal_dest),
            }
            try:
                resp = requests.post(f"{API_BASE_URL}/score", json=payload, timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"Scored & Logged: `{data['tx_id']}` -> **{data['system_decision']}**")
                    st.json(data)
                else:
                    st.error(f"API returned status {resp.status_code}: {resp.text}")
            except requests.exceptions.RequestException as exc:
                st.warning(
                    "FastAPI server (`127.0.0.1:8000`) is not reachable right now. "
                    "Start it in your terminal with `uvicorn --app-dir src api:app --reload --port 8000`, "
                    "or use **Simulate Transactions** in the sidebar."
                )
                st.caption(f"Connection detail: {exc}")
        else:
            st.info("Submit the form on the left to test real-time API scoring and queue ingestion.")

# ---------------------------------------------------------------------------
# TAB 3: Model Governance, Analytics & Practical Limitations
# ---------------------------------------------------------------------------
with tab_gov:
    st.subheader("Risk Analytics & Model Governance")

    if not alerts_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            type_summary = alerts_df.groupby("tx_type", as_index=False)["risk_score"].mean()
            fig_type = px.bar(
                type_summary,
                x="tx_type",
                y="risk_score",
                title="Mean Risk Score by Transaction Channel",
                labels={"tx_type": "Channel", "risk_score": "Mean Risk Score (0–100)"},
                color="tx_type",
            )
            fig_type.update_layout(showlegend=False)
            st.plotly_chart(fig_type, use_container_width=True)

        with c2:
            prio_summary = alerts_df.groupby("priority", as_index=False).size().rename(columns={"size": "count"})
            fig_prio = px.bar(
                prio_summary,
                x="priority",
                y="count",
                title="Alert Volume by Priority Tier",
                labels={"priority": "Priority Tier", "count": "Alert Count"},
                color="priority",
                color_discrete_map={"High": "#D9534F", "Medium": "#F0AD4E", "Low": "#5CB85C"},
            )
            fig_prio.update_layout(showlegend=False)
            st.plotly_chart(fig_prio, use_container_width=True)
    else:
        st.info("No alert data available yet. Simulate transactions in the sidebar to populate risk charts.")

    st.divider()
    st.subheader("Model Card & Validation Metrics (Imbalanced Fraud Detection)")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Algorithm", "HistGradientBoosting")
    g2.metric("Fraud Recall", "0.9825", help="Captures 98.25% of fraud cases to minimize financial loss.")
    g3.metric("PR-AUC", "0.9297", help="Precision-Recall AUC under ~0.11% fraud class imbalance.")
    g4.metric("Precision", "0.5642", help="Balanced with analyst triage to prevent false-positive customer lockouts.")

    st.divider()
    col_pol, col_lim = st.columns(2)

    with col_pol:
        st.subheader("Operational Routing Policy (SLA)")
        st.markdown(
            """
- **🟢 Low Risk (`Score < 40`):** `AUTO_APPROVED` — Zero customer friction for routine retail payments.
- **🟠 Medium / High Risk (`Score 40 – 84`):** `HOLD_FOR_TRIAGE` — Routed to analyst queue with plain-English risk drivers.
- **🔴 Critical Risk (`Score ≥ 85`):** `CRITICAL_HOLD_AND_ESCALATE` — Immediate temporary freeze & mandatory analyst note before disposition.
            """
        )

    with col_lim:
        st.subheader("Production Scaling & Known Limitations")
        st.markdown(
            """
- **Synthetic Dataset Gap:** PaySim lacks device fingerprints, IP/ASN reputation, geolocation, and rolling customer velocity features.
- **Concurrency & Storage:** SQLite fits local single-node demos; production banking requires PostgreSQL + Kafka/Redis event streaming.
- **Explainability & Concept Drift:** Static rule-based reason codes should evolve into live SHAP explanations alongside scheduled drift monitoring.
            """
        )

if auto_refresh:
    time.sleep(5)
    st.rerun()