
import hashlib
import io

import pandas as pd
import plotly.express as px
import streamlit as st

from services.api_client import APIError, scan_csv


REQUIRED_COLUMNS = {
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
}


def render():
    st.title("Batch Fraud Scanning")
    st.markdown(
        "### Transaction Risk Assessment\n"
        "Upload a transaction CSV and analyse multiple transactions "
        "using the trained Random Forest model."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="Maximum file size: 20 MB. Maximum rows: 50,000.",
        key="batch_csv_upload",
    )

    if uploaded_file is None:
        st.session_state.pop("batch_scan_result", None)
        st.session_state.pop("batch_scan_filename", None)
        st.session_state.pop("batch_scan_signature", None)

        st.info("Upload a CSV file to begin batch fraud detection.")
        return

    # Identify the uploaded file by its actual content.
    file_content = uploaded_file.getvalue()
    file_signature = hashlib.sha256(file_content).hexdigest()

    previous_signature = st.session_state.get("batch_scan_signature")

    if previous_signature != file_signature:
        st.session_state.pop("batch_scan_result", None)
        st.session_state.pop("batch_scan_filename", None)
        st.session_state["batch_scan_signature"] = file_signature

    st.subheader("File Information")
    st.write(f"**Filename:** {uploaded_file.name}")
    st.write(f"**File size:** {uploaded_file.size / (1024 * 1024):.2f} MB")

    try:
        preview = pd.read_csv(io.BytesIO(file_content), nrows=6)
    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
    ):
        st.error("Unable to preview this CSV. Check its encoding and format.")
        return

    preview.columns = [str(column).strip() for column in preview.columns]

    if preview.columns.duplicated().any():
        st.error("The CSV contains duplicate column names.")
        return

    missing_columns = sorted(REQUIRED_COLUMNS - set(preview.columns))

    if missing_columns:
        st.error(
            "Missing required model columns: "
            + ", ".join(missing_columns)
        )
        st.caption(
            "Required: step, type, amount, oldbalanceOrg, oldbalanceDest"
        )
        return

    st.subheader("Transaction Preview")
    st.dataframe(preview, width="stretch", hide_index=True)

    st.caption(
        "Only the five required model features are used for prediction. "
        "Additional CSV columns are preserved in the results."
    )

    if st.button(
        "Run Fraud Scan",
        type="primary",
        width="stretch",
        key="run_batch_scan",
    ):
        with st.spinner("Analysing transactions..."):
            try:
                result = scan_csv(uploaded_file)

                st.session_state["batch_scan_result"] = result
                st.session_state["batch_scan_filename"] = uploaded_file.name
                st.session_state["batch_scan_signature"] = file_signature

            except APIError as error:
                st.error(str(error))
                return

    result = st.session_state.get("batch_scan_result")

    if not result:
        return

    st.divider()
    st.subheader("Scan Summary")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Total Transactions", f"{result['total_transactions']:,}")
    metric2.metric("Fraud Detected", f"{result['fraud_count']:,}")
    metric3.metric("Legitimate", f"{result['legitimate_count']:,}")
    metric4.metric("Fraud Rate", f"{result['fraud_percentage']:.2f}%")

    st.caption(
        f"Model threshold: {result['threshold']:.4f} | "
        f"Average fraud probability: "
        f"{result['average_fraud_probability']:.2%}"
    )

    results = pd.DataFrame(result["results"])

    if results.empty:
        st.warning("The scan completed, but no result rows were returned.")
        return

    if "anomaly_score" in results.columns:
        st.divider()
        st.subheader("Experimental Anomaly Signals")

        anomaly_count = int(results["is_anomaly"].sum())

        st.caption(
            f"{anomaly_count:,} transactions received an experimental "
            "Isolation Forest anomaly signal. This is not a confirmed fraud verdict."
        )

    st.divider()
    st.subheader("Fraud Analysis")

    chart_col, probability_col = st.columns(2)

    with chart_col:
        prediction_counts = (
            results["prediction"]
            .value_counts()
            .reindex(["FRAUD", "LEGITIMATE"], fill_value=0)
            .rename_axis("Prediction")
            .reset_index(name="Transactions")
        )

        fig = px.pie(
            prediction_counts,
            names="Prediction",
            values="Transactions",
            hole=0.58,
            title="Prediction Distribution",
        )

        st.plotly_chart(fig, width="stretch")

    with probability_col:
        fig = px.histogram(
            results,
            x="fraud_probability",
            nbins=20,
            title="Fraud Probability Distribution",
            labels={"fraud_probability": "Fraud Probability"},
        )

        fig.add_vline(
            x=result["threshold"],
            line_dash="dash",
            annotation_text="Decision Threshold",
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader("Flagged Transactions")

    flagged = results[results["prediction"] == "FRAUD"].copy()

    if flagged.empty:
        st.success("No transactions were flagged as fraud.")
    else:
        st.warning(f"{len(flagged):,} transactions flagged for review.")

        st.dataframe(
            flagged.sort_values("fraud_probability", ascending=False),
            width="stretch",
            hide_index=True,
        )

    with st.expander("View all transaction results"):
        st.dataframe(
            results,
            width="stretch",
            hide_index=True,
        )

    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Scan Report (CSV)",
        data=csv_data,
        file_name="fraudshield_scan_results.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )


if __name__ == "__main__":
    render()
