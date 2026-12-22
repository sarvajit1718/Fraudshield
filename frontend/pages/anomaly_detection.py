
import hashlib
import io

import pandas as pd
import streamlit as st

from services.api_client import APIError, scan_anomalies, get_network
from pages.network_analysis import create_network_figure

REQUIRED_COLUMNS = {
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "nameDest",
    "nameOrig",
}

MAX_SELECTED = 5
NETWORK_LIMIT = 50

def parse_anomaly_flag(value):
    """Safely parse anomaly flags returned by the backend."""
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"true", "1"}:
            return True

        if normalized in {"false", "0"}:
            return False

    raise ValueError(f"Invalid anomaly flag: {value!r}")

def render():
    st.title("Anomaly Detection")
    st.markdown("### Unusual Transaction Behaviour")

    st.info(
        "Upload transaction data containing sender and receiver account IDs. "
        "Historical behavioural features will be generated automatically."
    )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="Maximum file size: 20 MB. Maximum rows: 50,000.",
        key="anomaly_csv_upload",
    )

    if uploaded_file is None:
        st.session_state.pop("anomaly_scan_result", None)
        st.session_state.pop("anomaly_scan_signature", None)
        st.session_state.pop("anomaly_network_results", None)
        st.session_state.pop("anomaly_manual_selection", None)
        return

    file_content = uploaded_file.getvalue()
    file_signature = hashlib.sha256(file_content).hexdigest()

    previous_signature = st.session_state.get(
        "anomaly_scan_signature"
    )

    if previous_signature != file_signature:
        st.session_state.pop("anomaly_scan_result", None)
        st.session_state.pop("anomaly_network_results", None)
        st.session_state.pop("anomaly_manual_selection", None)
        st.session_state["anomaly_scan_signature"] = file_signature

    st.write(f"**Filename:** {uploaded_file.name}")
    st.write(f"**File size:** {uploaded_file.size / (1024 * 1024):.2f} MB")

    try:
        preview = pd.read_csv(
            io.BytesIO(file_content),
            nrows=5,
        )
    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
    ):
        st.error("Unable to read this CSV file. Check its format and encoding.")
        return

    preview.columns = [str(column).strip() for column in preview.columns]

    if preview.columns.duplicated().any():
        st.error("The CSV contains duplicate column names.")
        return

    missing = sorted(REQUIRED_COLUMNS - set(preview.columns))

    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.caption(
            "Required: step, type, amount, oldbalanceOrg, "
            "oldbalanceDest, nameOrig, nameDest"
        )
        return

    st.subheader("Transaction Preview")
    st.dataframe(preview, width="stretch", hide_index=True)

    if st.button(
        "Run Anomaly Detection",
        type="primary",
        width="stretch",
        key="run_anomaly_scan",
    ):
        st.session_state.pop("anomaly_scan_result", None)
        st.session_state.pop("anomaly_network_results", None)
        st.session_state.pop("anomaly_manual_selection", None)

        with st.spinner("Detecting anomalies..."):
            try:
                result = scan_anomalies(uploaded_file)

                st.session_state["anomaly_scan_result"] = result
                st.session_state["anomaly_scan_signature"] = file_signature

            except APIError as error:
                st.error(str(error))
                return

    result = st.session_state.get("anomaly_scan_result")

    if not result:
        return

    results = pd.DataFrame(result.get("results", []))

    if results.empty:
        st.warning("No results returned.")
        return

    required_result_columns = {
        "anomaly_score",
        "is_anomaly",
        "nameOrig",
        "nameDest",
    }

    if not required_result_columns.issubset(results.columns):
        st.error(
            "Backend did not return the expected anomaly results, "
            "including sender and receiver account IDs."
        )
        return

    try:
        results["is_anomaly"] = results["is_anomaly"].map(
            parse_anomaly_flag
        )
    except ValueError as error:
        st.error(f"Invalid anomaly response from backend: {error}")
        return

    flagged = results[results["is_anomaly"]].copy()
    anomaly_count = len(flagged)

    st.divider()
    st.subheader("Anomaly Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", f"{len(results):,}")
    col2.metric("Anomalies", f"{anomaly_count:,}")
    col3.metric(
        "Anomaly Rate",
        f"{anomaly_count / len(results) * 100:.2f}%",
    )

    st.caption(
        "Anomaly signals are experimental and do not necessarily "
        "indicate fraud."
    )

    st.divider()
    st.subheader("Manual Anomaly Investigation")

    if flagged.empty:
        st.success("No anomalous transactions detected.")
    else:
        st.warning(
            f"{anomaly_count:,} transactions flagged for review."
        )

        st.write(
            "Select the transactions you want to investigate. "
            "You can select up to five at a time."
        )

        display_columns = [
            column
            for column in [
                "step",
                "type",
                "amount",
                "nameOrig",
                "nameDest",
                "fraud_probability",
                "anomaly_score",
                "anomaly_status",
            ]
            if column in flagged.columns
        ]

        selection_data = flagged[display_columns].copy()
        selection_data.insert(0, "Investigate", False)
        selection_data = selection_data.reset_index(drop=True)

        edited_data = st.data_editor(
            selection_data,
            width="stretch",
            hide_index=True,
            key="anomaly_manual_selection",
            num_rows="fixed",
            disabled=[
                column
                for column in selection_data.columns
                if column != "Investigate"
            ],
            column_config={
                "Investigate": st.column_config.CheckboxColumn(
                    "Select",
                    help="Select this transaction for network investigation.",
                    default=False,
                )
            },
        )

        selected = edited_data[edited_data["Investigate"]].copy()

        st.caption(
            f"{len(selected)} transaction(s) selected. "
            f"Maximum per investigation: {MAX_SELECTED}."
        )

        account_role = st.radio(
            "Which account should be investigated?",
            ["Sender account", "Receiver account"],
            horizontal=True,
            key="anomaly_account_role",
        )

        if st.button(
            "Investigate Selected Transactions",
            type="primary",
            width="stretch",
            key="investigate_selected_anomalies",
            disabled=selected.empty,
        ):
            if len(selected) > MAX_SELECTED:
                st.error(
                    f"Select no more than {MAX_SELECTED} transactions at a time."
                )
            else:
                account_column = (
                    "nameOrig"
                    if account_role == "Sender account"
                    else "nameDest"
                )

                network_results = []
                progress = st.progress(0)

                with st.spinner("Investigating account networks..."):
                    for index, (_, transaction) in enumerate(
                        selected.iterrows()
                    ):
                        account_id = str(
                            transaction[account_column]
                        ).strip()

                        try:
                            network_data = get_network(
                                account_id,
                                limit=NETWORK_LIMIT,
                                offset=0,
                            )

                            network_results.append({
                                "transaction": transaction.to_dict(),
                                "account_id": account_id,
                                "network": network_data,
                                "error": None,
                            })

                        except APIError as error:
                            network_results.append({
                                "transaction": transaction.to_dict(),
                                "account_id": account_id,
                                "network": None,
                                "error": str(error),
                            })

                        progress.progress((index + 1) / len(selected))

                st.session_state["anomaly_network_results"] = network_results

    network_results = st.session_state.get(
        "anomaly_network_results",
        [],
    )

    if network_results:
        st.divider()
        st.subheader("Account Network Investigation")

        for index, item in enumerate(network_results, start=1):
            transaction = item["transaction"]
            account_id = item["account_id"]

            with st.expander(
                f"Investigation {index}: Account {account_id}",
                expanded=True,
            ):
                st.write(
                    f"**Transaction type:** {transaction.get('type', 'Unknown')}"
                )
                st.write(
                    f"**Transaction amount:** "
                    f"{float(transaction.get('amount', 0)):,.2f}"
                )
                st.write(
                    f"**Anomaly score:** "
                    f"{float(transaction.get('anomaly_score', 0)):.4f}"
                )

                if item["error"]:
                    st.error(item["error"])
                    continue

                network = item["network"]
                graph_data = network.get("graph", {})

                if graph_data.get("nodes"):
                    figure = create_network_figure(graph_data)

                    st.plotly_chart(
                        figure,
                        width="stretch",
                        config={"displaylogo": False},
                        key=f"anomaly_network_graph_{index}",
                    )

                    st.caption(
                        "Gold: investigated account | Blue: connected account | "
                        "Red edge: relationship containing fraud-labelled "
                        "transactions | Blue edge: no fraud-labelled transactions."
                    )

                    st.caption(
                        f"Transactions in network: "
                        f"{network.get('total_transactions', 0):,} | "
                        f"Fraud-labelled: "
                        f"{network.get('fraud_transactions', 0):,}"
                    )
                else:
                    st.info("No network connections were found for this account.")

    st.divider()

    with st.expander("View all anomaly results"):
        st.dataframe(
            results,
            width="stretch",
            hide_index=True,
        )

    st.download_button(
        "Download Anomaly Report",
        results.to_csv(index=False).encode("utf-8"),
        "fraudshield_anomaly_results.csv",
        "text/csv",
        width="stretch",
    )

if __name__ == "__main__":
    render()