import pandas as pd
import plotly.express as px
import streamlit as st

from services.api_client import check_health

# --------------------------------------------------
# DATA HELPERS
# --------------------------------------------------

def get_batch_data():
    return st.session_state.get("batch_scan_result")

def get_anomaly_data():
    return st.session_state.get("anomaly_scan_result")

def get_network_data():
    return st.session_state.get("network_result")

def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#A8B6C8", family="Arial"),
        margin=dict(l=15, r=15, t=45, b=15),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.15,
            xanchor="center",
            x=0.5,
        ),
    )
    return fig

def metric_card(label, value, color="#F1F5F9", detail=None):
    detail_html = (
        f'<div style="color:#71839A;font-size:11px;margin-top:7px;">'
        f'{detail}</div>'
        if detail else ""
    )

    st.markdown(
        f"""
        <div style="
            background:#111C2E;
            border:1px solid #24344A;
            border-radius:10px;
            padding:17px 18px;
            min-height:105px;">
            <div style="
                color:#A8B6C8;
                font-size:11px;
                font-weight:600;
                letter-spacing:1px;
                text-transform:uppercase;">
                {label}
            </div>
            <div style="
                color:{color};
                font-size:27px;
                font-weight:750;
                margin-top:8px;">
                {value}
            </div>
            {detail_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

def render():

    healthy = check_health()
    st.session_state["backend_healthy"] = healthy

    batch = get_batch_data()
    anomaly = get_anomaly_data()
    network = get_network_data()

    batch_results = pd.DataFrame(
        batch.get("results", [])
    ) if batch else pd.DataFrame()

    anomaly_results = pd.DataFrame(
        anomaly.get("results", [])
    ) if anomaly else pd.DataFrame()

    # --------------------------------------------------
    # HEADER
    # --------------------------------------------------

    header_col, action_col = st.columns([3, 1])

    with header_col:
        st.title("FraudShield Command Center")
        st.markdown(
            """
            <div style="color:#2DD4BF;font-size:13px;font-weight:650;">
                FINANCIAL FRAUD INTELLIGENCE OVERVIEW
            </div>
            <div style="color:#A8B6C8;font-size:13px;margin-top:7px;">
                Unified monitoring for transaction scoring, behavioural
                anomaly detection and account network investigation.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with action_col:
        st.write("")
        st.write("")
        if st.button("↻ Refresh Dashboard", width="stretch"):
            st.rerun()

    st.divider()

    # --------------------------------------------------
    # SYSTEM STATUS
    # --------------------------------------------------

    st.markdown("### System Status")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "Backend API",
            "Operational" if healthy else "Offline",
            "#22C55E" if healthy else "#EF4444",
            "FastAPI health endpoint",
        )

    with c2:
        metric_card(
            "Platform Version",
            "v1.0.0",
            "#2DD4BF",
            "FraudShield academic edition",
        )

    with c3:
        metric_card(
            "Detection Modules",
            "5 Available" if healthy else "API Offline",
            "#2DD4BF" if healthy else "#EF4444",
            "Scoring · Batch · SHAP · Anomaly · Network",
        )

    if healthy:
        st.success("Backend connection established.")
    else:
        st.error(
            "Backend unavailable. Start the FastAPI server "
            "to use detection modules."
        )

    st.markdown(
        """
        <div style="
            background:rgba(20,184,166,.09);
            border:1px solid rgba(20,184,166,.35);
            border-radius:8px;
            padding:12px 15px;
            color:#A8B6C8;
            font-size:12px;
            margin:12px 0 20px 0;">
            <span style="color:#2DD4BF;font-weight:700;">INFO</span>
            &nbsp; Dashboard analytics are based on actual scans and
            investigations performed during this application session.
            No simulated transaction statistics are displayed.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------
    # TRANSACTION INTELLIGENCE
    # --------------------------------------------------

    st.markdown("### Transaction Intelligence")

    if batch and not batch_results.empty:

        total = int(batch.get("total_transactions", len(batch_results)))
        fraud = int(batch.get("fraud_count", 0))
        legitimate = int(batch.get("legitimate_count", 0))
        fraud_rate = float(batch.get("fraud_percentage", 0))
        avg_probability = float(
            batch.get("average_fraud_probability", 0)
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("Transactions Scanned", f"{total:,}")

        with c2:
            metric_card("Fraud Predictions", f"{fraud:,}", "#EF4444")

        with c3:
            metric_card("Legitimate", f"{legitimate:,}", "#22C55E")

        with c4:
            metric_card(
                "Predicted Fraud Rate",
                f"{fraud_rate:.2f}%",
                "#F59E0B",
            )

        st.caption(
            f"Latest batch scan · Average fraud probability: "
            f"{avg_probability:.2%}"
        )

        chart1, chart2 = st.columns([1, 1.5])

        with chart1:
            st.markdown("#### Transaction Classification")

            if "prediction" in batch_results.columns:
                counts = (
                    batch_results["prediction"]
                    .value_counts()
                    .rename_axis("Classification")
                    .reset_index(name="Transactions")
                )

                fig = px.pie(
                    counts,
                    names="Classification",
                    values="Transactions",
                    hole=0.68,
                    color="Classification",
                    color_discrete_map={
                        "FRAUD": "#EF4444",
                        "LEGITIMATE": "#14B8A6",
                    },
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent",
                )

                st.plotly_chart(
                    style_chart(fig),
                    width="stretch",
                    config={"displaylogo": False},
                )

        with chart2:
            st.markdown("#### Fraud Probability Distribution")

            if "fraud_probability" in batch_results.columns:
                fig = px.histogram(
                    batch_results,
                    x="fraud_probability",
                    nbins=25,
                    labels={
                        "fraud_probability": "Fraud Probability",
                        "count": "Transactions",
                    },
                    color_discrete_sequence=["#14B8A6"],
                )

                threshold = batch.get("threshold")

                if threshold is not None:
                    fig.add_vline(
                        x=float(threshold),
                        line_dash="dash",
                        line_color="#F59E0B",
                        annotation_text="Decision Threshold",
                    )

                st.plotly_chart(
                    style_chart(fig),
                    width="stretch",
                    config={"displaylogo": False},
                )

        if batch.get("threshold") is not None:
            st.caption(
                f"Random Forest decision threshold: "
                f"{float(batch['threshold']):.4f}"
            )

    else:
        st.info(
            "No batch scan data yet. Complete a scan in Batch Scanning "
            "to populate transaction intelligence."
        )

    st.divider()

    # --------------------------------------------------
    # ANOMALY INTELLIGENCE
    # --------------------------------------------------

    st.markdown("### Anomaly Intelligence")

    if anomaly and not anomaly_results.empty:

        total_anomaly = len(anomaly_results)

        if "is_anomaly" in anomaly_results.columns:
            flags = anomaly_results["is_anomaly"].fillna(False)

            if flags.dtype == object:
                flags = (
                    flags.astype(str)
                    .str.strip()
                    .str.lower()
                    .isin(["true", "1", "yes"])
                )
            else:
                flags = flags.astype(bool)

            anomaly_count = int(flags.sum())
        else:
            anomaly_count = 0

        normal_count = total_anomaly - anomaly_count
        anomaly_rate = (
            anomaly_count / total_anomaly * 100
            if total_anomaly else 0
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("Transactions Analysed", f"{total_anomaly:,}")

        with c2:
            metric_card("Anomaly Signals", f"{anomaly_count:,}", "#F59E0B")

        with c3:
            metric_card("Anomaly Rate", f"{anomaly_rate:.2f}%", "#2DD4BF")

        left, right = st.columns([1, 1.5])

        with left:
            st.markdown("#### Anomaly Distribution")

            fig = px.pie(
                names=["Anomalous", "Normal"],
                values=[anomaly_count, normal_count],
                hole=0.68,
                color=["Anomalous", "Normal"],
                color_discrete_map={
                    "Anomalous": "#F59E0B",
                    "Normal": "#14B8A6",
                },
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch",
                config={"displaylogo": False},
            )

        with right:
            st.markdown("#### Anomaly Score Distribution")

            if "anomaly_score" in anomaly_results.columns:
                fig = px.histogram(
                    anomaly_results,
                    x="anomaly_score",
                    nbins=25,
                    color_discrete_sequence=["#F59E0B"],
                )

                st.plotly_chart(
                    style_chart(fig),
                    width="stretch",
                    config={"displaylogo": False},
                )
            else:
                st.info("Anomaly score distribution is unavailable.")

        st.caption(
            "Isolation Forest signals identify unusual behaviour; "
            "they are not confirmed fraud classifications."
        )

    else:
        st.info(
            "No anomaly scan data yet. Run Anomaly Detection to "
            "populate this section."
        )

    st.divider()

    # --------------------------------------------------
    # NETWORK INTELLIGENCE
    # --------------------------------------------------

    st.markdown("### Network Intelligence")

    if network:

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Investigated Account",
                str(network.get("account_id", "Unknown")),
                "#2DD4BF",
            )

        with c2:
            metric_card(
                "Total Transactions",
                f"{network.get('total_transactions', 0):,}",
            )

        with c3:
            metric_card(
                "Incoming Transactions",
                f"{network.get('incoming_transactions', 0):,}",
                "#22C55E",
            )

        with c4:
            metric_card(
                "Outgoing Transactions",
                f"{network.get('outgoing_transactions', 0):,}",
            )

        st.caption(
            f"Fraud-labelled transactions: "
            f"{network.get('fraud_transactions', 0):,}"
        )

        st.caption(
            f"Graph scope: "
            f"{network.get('graph_representation', 'Not specified')}"
        )

    else:
        st.info(
            "No account investigation data yet. Investigate an account "
            "through Network Investigation or Anomaly Detection."
        )

    st.divider()

    # --------------------------------------------------
    # RECENT INVESTIGATION ACTIVITY
    # --------------------------------------------------

    st.markdown("### Recent Investigation Activity")

    activity = []

    if batch:
        activity.append({
            "Module": "Batch Scanning",
            "Status": "Completed",
            "Details": (
                f"{batch.get('total_transactions', 0):,} transactions scanned"
            ),
        })

    if anomaly:
        activity.append({
            "Module": "Anomaly Detection",
            "Status": "Completed",
            "Details": f"{len(anomaly_results):,} transactions analysed",
        })

    if network:
        activity.append({
            "Module": "Network Investigation",
            "Status": "Completed",
            "Details": f"Account: {network.get('account_id', 'Unknown')}",
        })

    if activity:
        st.dataframe(
            pd.DataFrame(activity),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No investigation activity recorded in this session.")

    # --------------------------------------------------
    # DISCLAIMER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "FraudShield is an academic financial fraud detection platform. "
        "Random Forest predictions and Isolation Forest anomaly signals "
        "are decision-support indicators, not definitive proof of fraud."
    )

if __name__ == "__main__":
    render()
