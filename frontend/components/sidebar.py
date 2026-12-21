import streamlit as st

PAGES = {
    "Command Center": "dashboard",
    "Fraud Detection": "fraud_detection",
    "Batch Scanning": "batch_scanning",
    "Explainability": "explainability",
    "Anomaly Detection": "anomaly_detection",
    "Network Investigation": "network_analysis",
}

def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("# 🛡️ FraudShield")
        st.caption("AI-POWERED FRAUD INTELLIGENCE")
        st.divider()

        st.markdown("### Navigation")

        selected = st.radio(
            "Select module",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
            key="navigation",
        )

        st.divider()
        st.caption("SYSTEM STATUS")

        if st.session_state.get("backend_healthy", False):
            st.success("API Connected")
        else:
            st.error("API Disconnected")

        st.divider()
        st.caption("FraudShield v1.0.0")
        st.caption("Financial Intelligence Platform")

    return PAGES[selected]
