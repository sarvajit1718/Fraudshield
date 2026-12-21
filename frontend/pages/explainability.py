import pandas as pd
import plotly.express as px
import streamlit as st

from components.transaction_form import render_transaction_form
from services.api_client import APIError, explain_transaction


def render():
    st.title("Explainable AI")
    st.markdown(
        "### Model Decision Transparency\n"
        "Understand which transaction features influenced the model prediction."
    )

    st.divider()

    submitted, transaction = render_transaction_form("explainability")

    if submitted:
        with st.spinner("Generating SHAP explanation..."):
            try:
                result = explain_transaction(transaction)
                contributions = result.get("explanation", [])

                if not contributions:
                    st.warning("The API returned no feature contributions.")
                    return

                df = pd.DataFrame(contributions)

                required = {"feature", "contribution"}
                if not required.issubset(df.columns):
                    st.error("Unexpected explanation response format.")
                    return

                df["contribution"] = pd.to_numeric(
                    df["contribution"], errors="coerce"
                )
                df = df.dropna(subset=["contribution"])

                if df.empty:
                    st.warning("No valid SHAP contributions were returned.")
                    return

                df = df.sort_values(
                    "contribution",
                    key=lambda values: values.abs(),
                    ascending=True,
                )

                st.divider()
                st.subheader("Feature Contributions")

                fig = px.bar(
                    df,
                    x="contribution",
                    y="feature",
                    orientation="h",
                    color="contribution",
                    color_continuous_scale=["#EF4444", "#64748B", "#22C55E"],
                    labels={
                        "contribution": "SHAP Contribution",
                        "feature": "Transaction Feature",
                    },
                    title="Impact of Each Feature on the Model Output",
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#151F32",
                    plot_bgcolor="#151F32",
                    font_color="#E2E8F0",
                    coloraxis_showscale=False,
                )

                st.plotly_chart(fig, use_container_width=True)

                st.caption(
                    "Positive and negative SHAP values indicate the direction "
                    "of each feature's contribution to the model output. "
                    "They are not transaction probabilities."
                )

                st.dataframe(
                    df.sort_values(
                        "contribution",
                        key=lambda values: values.abs(),
                        ascending=False,
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            except APIError as error:
                st.error(str(error))


if __name__ == "__main__":
    render()
