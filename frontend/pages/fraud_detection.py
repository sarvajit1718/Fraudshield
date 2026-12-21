import streamlit as st

from components.transaction_form import render_transaction_form
from components.result_cards import render_prediction_result
from services.api_client import APIError, predict_fraud


def render():
    st.title("Fraud Detection")
    st.markdown(
        "### Transaction Risk Assessment\n"
        "Evaluate a financial transaction using the trained Random Forest model."
    )

    st.divider()

    submitted, transaction = render_transaction_form("fraud_detection")

    if submitted:
        with st.spinner("Analysing transaction..."):
            try:
                result = predict_fraud(transaction)

                st.divider()
                st.subheader("Detection Result")
                render_prediction_result(result)

            except APIError as error:
                st.error(str(error))


if __name__ == "__main__":
    render()
