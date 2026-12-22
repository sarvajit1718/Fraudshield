import streamlit as st

PAGES = {
    "▦  Command Center": "dashboard",
    "♙  Fraud Detection": "fraud_detection",
    "♧  Batch Scanning": "batch_scanning",
    "▥  Explainability": "explainability",
    "⌕  Anomaly Detection": "anomaly_detection",
    "✣  Network Investigation": "network_analysis",
}


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:12px;padding:8px 0 24px 0;">
                <div style="
                    width:38px;height:38px;
                    display:flex;align-items:center;justify-content:center;
                    background:rgba(20,184,166,.12);
                    border:1px solid #167E7A;
                    border-radius:9px;
                    color:#2DD4BF;
                    font-size:21px;">⛨</div>
                <div>
                    <div style="color:#F1F5F9;font-size:17px;font-weight:700;">
                        FraudShield
                    </div>
                    <div style="
                        color:#2DD4BF;font-size:10px;
                        font-weight:700;letter-spacing:1.2px;">
                        AI-POWERED FRAUD<br>INTELLIGENCE
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
            key="navigation",
        )

        st.markdown("---")

        healthy = st.session_state.get("backend_healthy", False)
        status_color = "#22C55E" if healthy else "#EF4444"
        status_text = "API Connected" if healthy else "API Disconnected"

        st.markdown(
            f"""
            <div style="
                background:#111C2E;
                border:1px solid #24344A;
                border-radius:8px;
                padding:10px 12px;
                display:flex;
                align-items:center;
                gap:9px;">
                <span style="
                    width:8px;height:8px;
                    background:{status_color};
                    border-radius:50%;
                    display:inline-block;"></span>
                <span style="color:#F1F5F9;font-size:12px;">
                    {status_text}
                </span>
            </div>
            <div style="
                display:flex;justify-content:space-between;
                padding:12px 2px;
                color:#71839A;font-size:11px;">
                <span>Platform v1.0.0</span>
                <span style="font-weight:700;">SOC</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return PAGES[selected]


if __name__ == "__main__":
    render_sidebar()
