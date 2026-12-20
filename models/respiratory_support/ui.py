"""Streamlit interface for the respiratory-support research model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from models.streamlit_compat import stretch_width

from .pipeline import (
    CLASS_DISPLAY,
    DAILY_INPUTS,
    FEATURE_NAMES,
    build_model_features,
    explain_prediction,
)


def render(bundle: dict) -> None:
    st.subheader("Daily patient data")
    st.write(
        "Enter up to fourteen consecutive ICU-day summaries. The model estimates the next "
        "day’s support category. Blank values are missing; earlier values are carried forward, "
        "then training-set medians fill gaps with no earlier value."
    )

    with st.expander("Input fields and units", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [{"Field": item["label"], "Unit / values": item["help"]} for item in DAILY_INPUTS]
            ),
            hide_index=True,
            **stretch_width(),
        )

    # Use explicit numeric dtypes for blank cells. Otherwise an all-None/object
    # column may be inferred as an integer column by the browser editor.
    initial_data = pd.DataFrame({"ICU day": pd.Series(range(1, 15), dtype="int64")})
    for item in DAILY_INPUTS:
        initial_data[item["key"]] = pd.Series([np.nan] * 14, dtype="float64")
    column_config = {
        "ICU day": st.column_config.NumberColumn(
            "ICU day", min_value=1, max_value=60, step=1, required=True
        )
    }
    for item in DAILY_INPUTS:
        column_config[item["key"]] = st.column_config.NumberColumn(
            item["label"],
            help=item["help"],
            min_value=item.get("min"),
            max_value=item.get("max"),
            step=1 if item["key"] == "Trach" else 0.01,
            format="%d" if item["key"] == "Trach" else "%.2f",
        )

    patient_days = st.data_editor(
        initial_data,
        column_config=column_config,
        num_rows="fixed",
        hide_index=True,
        **stretch_width(),
        key="respiratory_patient_day_editor",
    )

    if not st.button("Estimate next-day support", type="primary"):
        return

    days = patient_days.copy().dropna(subset=["ICU day"]).sort_values("ICU day")
    if days.empty:
        st.error("Enter at least one ICU day before running the model.")
    elif days["ICU day"].duplicated().any():
        st.error("Each row must use a different ICU day.")
    elif not any(days[item["key"]].notna().any() for item in DAILY_INPUTS):
        st.error("Enter at least one measured value before running the model.")
    else:
        _show_prediction(days, bundle)


def _show_prediction(days: pd.DataFrame, bundle: dict) -> None:
    try:
        features, preprocessing_note = build_model_features(days, bundle)
        probabilities = bundle["model"].predict_proba(features.loc[:, FEATURE_NAMES])[0]
    except ValueError as error:
        st.error(str(error))
        return

    class_names = bundle["class_names"]
    order = np.argsort(probabilities)[::-1]
    winner = class_names[int(order[0])]
    st.divider()
    st.subheader("Model output")
    st.metric("Most likely next-day category", CLASS_DISPLAY.get(winner, winner))
    st.caption(
        f"Model score for this category: {probabilities[int(order[0])]:.1%}. "
        "Scores are model probabilities and have not been established as calibrated clinical risks."
    )
    table = pd.DataFrame(
        {
            "Category": [CLASS_DISPLAY.get(class_names[int(i)], class_names[int(i)]) for i in order],
            "Model score": [f"{probabilities[int(i)]:.1%}" for i in order],
        }
    )
    st.dataframe(table, hide_index=True, **stretch_width())
    st.caption(preprocessing_note)

    st.subheader("Patient-level explanation (SHAP)")
    st.caption("Feature contributions are relative to the selected class baseline; they are not causal effects.")
    try:
        shap_values, base_values = explain_prediction(bundle, features, winner)
        class_index = class_names.index(winner)
        figure, axis = plt.subplots(figsize=(10, 6))
        import shap

        plt.sca(axis)
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[class_index],
                base_values=base_values[class_index],
                data=features.loc[:, FEATURE_NAMES].iloc[0].to_numpy(),
                feature_names=FEATURE_NAMES,
            ),
            max_display=12,
            show=False,
        )
        st.pyplot(figure, **stretch_width())
        plt.close(figure)
    except Exception as error:
        st.info(f"A patient-level SHAP chart could not be generated in this environment: {error}")
