import streamlit as st


def render_prediction_result(result: dict) -> None:
    prediction = result.get("prediction", "UNKNOWN")
    probability = result.get("fraud_probability", 0.0)
    threshold = result.get("threshold", 0.0)

    if prediction == "FRAUD":
        st.error("🚨 Potential Fraud Detected")
    elif prediction == "LEGITIMATE":
        st.success("✓ Transaction Classified as Legitimate")
    else:
        st.warning("Unknown prediction result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Fraud Probability", f"{probability:.2%}")

    with col2:
        st.metric("Decision Threshold", f"{threshold:.2%}")

    st.progress(max(0.0, min(1.0, probability)))


def render_anomaly_result(result: dict) -> None:
    is_anomaly = result.get("is_anomaly", False)

    if is_anomaly:
        st.warning("⚠️ Anomalous Transaction Detected")
    else:
        st.success("No anomaly detected")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Anomaly Score", f"{result.get('anomaly_score', 0):.4f}")

    with col2:
        st.metric("Threshold", f"{result.get('threshold', 0):.4f}")

    st.caption(f"Status: {result.get('status', 'Unknown')}")
st.caption(
    "This is a model prediction for investigation support, "
    "not definitive proof of fraudulent activity."
)