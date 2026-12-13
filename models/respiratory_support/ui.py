"""Streamlit interface for the respiratory-support research model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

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
        "Enter up to fourteen consecutive ICU-day summaries. The prediction is for the day "
        "after the last row you provide. Leave unavailable fields blank; the pipeline carries "
        "forward the last value and uses training-set medians only when no earlier value exists."
    )

    with st.expander("Input fields and units", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [{"Field": item["label"], "Unit / values": item["help"]} for item in DAILY_INPUTS]
            ),
            hide_index=True,
            use_container_width=True,
        )

    # Use explicit numeric dtypes for blank cells. Otherwise an all-None/object
    # column may be inferred as an integer column by the browser editor.
    initial_data = pd.DataFrame({"ICU day": pd.Series(range(1, 15), dtype="int64")})
    for item in DAILY_INPUTS:
        dtype = "int64" if item["key"] == "Trach" else "float64"
        initial_data[item["key"]] = pd.Series([np.nan] * 14, dtype=dtype)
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
        use_container_width=True,
        key="respiratory_patient_day_editor",
    )

    if not st.button("Estimate next-day support", type="primary"):
        _render_information(bundle)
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
    _render_information(bundle)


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
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(preprocessing_note)

    st.subheader("Patient-level explanation (SHAP)")
    st.write(
        "The chart shows which model features moved the selected category's output above "
        "or below its baseline for this input. These are model associations, not causal "
        "effects or treatment recommendations."
    )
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
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)
    except Exception as error:
        st.info(f"A patient-level SHAP chart could not be generated in this environment: {error}")


def _render_information(bundle: dict) -> None:
    st.divider()
    with st.expander("About sepsis and respiratory support"):
        st.markdown(
            "Sepsis is a life-threatening organ dysfunction caused by a dysregulated response "
            "to infection. Respiratory support ranges from supplemental oxygen, through "
            "noninvasive ventilation delivered by a mask, to invasive ventilation delivered "
            "through an endotracheal tube or tracheostomy. ‘No respiratory support’ means no "
            "recorded support in the model's four-category outcome; it does not mean that a "
            "person is well or does not need care."
        )
        st.markdown(
            "This retrospective model was developed from de-identified ICU electronic health "
            "record data. Its categories and scores depend on the source data, documentation, "
            "preprocessing, and study population. Performance may differ across hospitals and patients."
        )
        st.markdown(
            "**Study context:** The supplied *From Risk to Action* paper describes development "
            "with MIMIC-IV and external evaluation with eICU-CRD. It reports external MacroAUC "
            "of 0.883 and reports weaker discrimination for noninvasive ventilation (ROC-AUC "
            "0.769) than for invasive ventilation and no-support states. These are the paper's "
            "original study results; this app has not independently revalidated its manual-entry pipeline. The "
            "paper calls for prospective evaluation before clinical use."
        )

    with st.expander("Model information"):
        st.write(f"Model version: {bundle.get('model_version', 'unspecified')}")
        st.write(f"Input feature count: {len(FEATURE_NAMES)}")
        st.write(f"Training source: {bundle.get('training_source', 'not recorded')}")
        st.write(f"Artifact note: {bundle.get('artifact_note', 'not recorded')}")
        metrics = bundle.get("reference_metrics")
        if metrics:
            st.write(
                "Reference metrics reported by the original research files; these do not "
                "evaluate the rebuilt artifact:"
            )
            st.json(metrics)
    st.caption("For research and education only · Do not use for clinical decisions")
