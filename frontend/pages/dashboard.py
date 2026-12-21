import streamlit as st

from services.api_client import check_health


def render():
    st.title("FraudShield Command Center")

    st.markdown(
        "### Financial Intelligence Overview\n"
        "Monitor system connectivity and access fraud investigation tools."
    )

    st.divider()

    healthy = check_health()
    st.session_state["backend_healthy"] = healthy

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Backend API", "Online" if healthy else "Offline")

    with col2:
        st.metric("Platform", "FraudShield v1.0.0")

    if healthy:
        st.success("FraudShield backend is responding.")
    else:
        st.error(
            "Backend is unavailable. Start the FastAPI server "
            "before using detection modules."
        )

    st.divider()
    st.subheader("Investigation Modules")

    modules = [
        ("Fraud Detection", "Random Forest transaction classification."),
        ("Explainable AI", "SHAP-based model decision explanations."),
        ("Anomaly Detection", "Behavioural anomaly analysis. Feature generation pending."),
        ("Network Investigation", "Account relationships and transaction analysis."),
    ]

    for name, description in modules:
        with st.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(description)

    st.divider()

    st.caption(
        "FraudShield is an academic financial fraud detection platform. "
        "Model predictions are decision-support signals, not definitive proof of fraud."
    )


if __name__ == "__main__":
    render()
