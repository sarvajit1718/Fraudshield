import streamlit as st

from components.transaction_form import render_transaction_form
from components.result_cards import render_prediction_result
from services.api_client import APIError, predict_fraud


def render():
    st.title("Fraud Detection")
    st.caption(
        "Score an individual financial transaction and inspect its fraud risk."
    )

    st.divider()

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### Transaction Parameters")
        st.caption("Enter the five core model features for inference.")

        submitted, transaction = render_transaction_form("fraud_detection")

    with right:
        st.markdown("### Risk Assessment Result")

        if submitted:
            with st.spinner("Analysing transaction..."):
                try:
                    result = predict_fraud(transaction)
                    st.session_state["fraud_detection_result"] = result
                except APIError as error:
                    st.session_state.pop("fraud_detection_result", None)
                    st.error(str(error))

        result = st.session_state.get("fraud_detection_result")

        if result:
            render_prediction_result(result)
        else:
            st.info("Submit transaction parameters to view the risk assessment.")

    st.divider()
    st.caption(
        "Model predictions support investigation and are not definitive proof "
        "of fraudulent activity."
    )


if __name__ == "__main__":
    render()
