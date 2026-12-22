from pathlib import Path

import streamlit as st

from components.sidebar import render_sidebar
from config.settings import APP_NAME, APP_ICON, PAGE_LAYOUT

from pages.dashboard import render as render_dashboard
from pages.fraud_detection import render as render_fraud_detection
from pages.batch_scanning import render as render_batch_scanning
from pages.explainability import render as render_explainability
from pages.anomaly_detection import render as render_anomaly_detection
from pages.network_analysis import render as render_network_analysis

st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout=PAGE_LAYOUT,
    initial_sidebar_state="expanded",
)

def load_styles():
    css_path = Path(__file__).parent / "assets" / "styles.css"

    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

def main():
    load_styles()

    pages = {
        "dashboard": render_dashboard,
        "fraud_detection": render_fraud_detection,
        "batch_scanning": render_batch_scanning,
        "explainability": render_explainability,
        "anomaly_detection": render_anomaly_detection,
        "network_analysis": render_network_analysis,
    }

    selected_page = render_sidebar()
    pages[selected_page]()

if __name__ == "__main__":
    main()
