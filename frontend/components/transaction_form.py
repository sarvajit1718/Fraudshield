import streamlit as st

from config.settings import TRANSACTION_TYPES


def render_transaction_form(key: str = "transaction"):
    with st.form(key=f"{key}_form"):
        st.subheader("Transaction Details")

        col1, col2 = st.columns(2)

        with col1:
            step = st.number_input(
                "Transaction Step",
                min_value=1,
                value=1,
                step=1,
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                TRANSACTION_TYPES,
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=10000.0,
                step=100.0,
                format="%.2f",
            )

        with col2:
            oldbalance_org = st.number_input(
                "Origin Account Balance",
                min_value=0.0,
                value=15000.0,
                step=100.0,
                format="%.2f",
            )

            oldbalance_dest = st.number_input(
                "Destination Account Balance",
                min_value=0.0,
                value=5000.0,
                step=100.0,
                format="%.2f",
            )

        submitted = st.form_submit_button(
            "Analyse Transaction",
            type="primary",
            use_container_width=True,
        )

    transaction = {
        "step": int(step),
        "type": transaction_type,
        "amount": float(amount),
        "oldbalanceOrg": float(oldbalance_org),
        "oldbalanceDest": float(oldbalance_dest),
    }

    return submitted, transaction
