import streamlit as st


def render():
    st.title("Anomaly Detection")

    st.markdown(
        "### Unusual Transaction Behaviour\n"
        "Identify transactions that deviate from expected behavioural patterns."
    )

    st.divider()

    st.info(
        "Anomaly detection requires historical transaction context "
        "to calculate engineered behavioural features."
    )

    st.subheader("Detection Requirements")

    requirements = [
        ("MAD Score", "Measures how unusual the transaction amount is."),
        ("Amount MAD Flag", "Indicates whether the amount exceeds the MAD-based threshold."),
        ("Receiver In-Degree", "Measures the receiver's incoming transaction connections."),
    ]

    for name, description in requirements:
        with st.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(description)

    st.warning(
        "This module is not yet enabled. The backend endpoint exists, "
        "but the frontend needs transaction-history-based feature "
        "generation before it can produce meaningful anomaly results."
    )

    st.caption(
        "Anomaly detection is supplementary and should not be treated "
        "as a definitive fraud verdict."
    )


if __name__ == "__main__":
    render()
