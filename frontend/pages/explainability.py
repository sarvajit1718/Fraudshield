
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
                    df["contribution"],
                    errors="coerce",
                )

                df = df.dropna(subset=["contribution"])

                if df.empty:
                    st.warning("No valid SHAP contributions were returned.")
                    return

                probability = result.get("fraud_probability")
                base_value = result.get("base_value")
                output_scale = result.get("output_scale", "Not specified")

                df = df.sort_values(
                    "contribution",
                    key=lambda values: values.abs(),
                    ascending=True,
                )

                st.divider()
                st.subheader("Feature Contributions")

                if probability is not None:
                    st.metric(
                        "Fraud Probability",
                        f"{float(probability):.2%}",
                    )

                if base_value is not None:
                    st.caption(
                        f"SHAP base value: {float(base_value):.6f}"
                    )

                st.caption(
                    f"SHAP output scale: {output_scale}"
                )

                fig = px.bar(
                    df,
                    x="contribution",
                    y="feature",
                    orientation="h",
                    color="contribution",
                    color_continuous_scale=[
                        "#EF4444",
                        "#64748B",
                        "#22C55E",
                    ],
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

                st.plotly_chart(fig, width="stretch")

                st.caption(
                    "Positive SHAP values increase the model output, "
                    "while negative values decrease it. SHAP contributions "
                    "are not individual transaction probabilities."
                )

                st.subheader("Contribution Details")

                st.dataframe(
                    df.sort_values(
                        "contribution",
                        key=lambda values: values.abs(),
                        ascending=False,
                    ),
                    width="stretch",
                    hide_index=True,
                )

            except APIError as error:
                st.error(str(error))

if __name__ == "__main__":
    render()