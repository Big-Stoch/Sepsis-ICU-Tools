"""Interactive, clearly labeled synthetic scenario interface for MVENT-TFMoE."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st
from models.streamlit_compat import stretch_width

PACKAGE = Path(__file__).resolve().parent / "mvent_tfmoe"
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from inference import Engine, PRESETS  # noqa: E402


STATES = ["No support", "Oxygen", "Noninvasive ventilation", "Invasive ventilation"]
FIELDS = [
    ("age", "Age (years)", 18, 90, 1),
    ("previous", "Previous support state", 0, 3, 1),
    ("current", "Current support state", 0, 3, 1),
    ("duration", "Current-state duration (hours)", 1, 48, 1),
    ("hr", "Heart rate (beats/min)", 40, 170, 1),
    ("rr", "Respiratory rate (breaths/min)", 6, 50, 1),
    ("spo2", "SpO₂ (%)", 70, 100, 1),
    ("fio2", "FiO₂ (%)", 21, 100, 1),
    ("ph", "Arterial pH", 7.0, 7.65, 0.01),
    ("co2", "PaCO₂ (mmHg)", 15, 110, 1),
]


@st.cache_resource(show_spinner="Loading and verifying MVENT-TFMoE weights…")
def _engine() -> Engine:
    return Engine(PACKAGE / "weights")


def _apply_preset() -> None:
    selected = st.session_state.get("mvent_preset", "Custom scenario")
    if selected == "Custom scenario":
        return
    preset = PRESETS[["Example A", "Example B", "Example C"].index(selected)]
    for key, value in preset.items():
        st.session_state[f"mvent_{key}"] = value


def render() -> None:
    st.subheader("MVENT-TFMoE · 24-hour transition model")
    st.write(
        "This model estimates the chance of a first observed change from the current "
        "respiratory-support state during the next 24 hours, when it may occur, and the "
        "possible destination states. It complements the next-day classifier, which predicts "
        "a four-class support category for the following day."
    )
    st.info(
        "This interactive form runs the original MVENT-TFMoE .pth weights. It builds a "
        "synthetic 72-hour history from the values below; it is a model demonstration, not "
        "inference from an uploaded or real patient history."
    )

    with st.expander("Model design", expanded=False):
        st.markdown(
            "The network encodes a 72-hour sequence with a GRU and a two-layer Transformer. "
            "The 308 sequence channels combine numeric measurements, freshness/missingness "
            "signals, treatment activity, respiratory-support evidence, relative time, and "
            "support-state indicators. Separate attention layers read up to 64 support-event "
            "tokens and 8 treatment-change tokens. A four-expert mixture uses a learned gate "
            "to combine context representations."
        )
        st.markdown(
            "A time head estimates the hazard of a first observed departure from the current "
            "state at each hour. A destination head estimates the competing state conditional "
            "on a departure, while excluding the starting state. Combining the hourly hazards "
            "and destination probabilities gives cumulative 8-, 16-, and 24-hour transition "
            "risk and destination probabilities. The checkpoint has 634,970 parameters."
        )
        st.caption(
            "The first model predicts a next-day support category from daily summaries. "
            "MVENT-TFMoE models time to a first observed state change from hourly history. "
            "A change is not necessarily escalation, intubation, or treatment benefit."
        )

    presets = st.selectbox(
        "Scenario starting point",
        ["Custom scenario", "Example A", "Example B", "Example C"],
        key="mvent_preset",
        on_change=_apply_preset,
    )
    preset = None if presets == "Custom scenario" else PRESETS[["Example A", "Example B", "Example C"].index(presets)]

    current_values = {}
    columns = st.columns(2)
    for i, (key, label, low, high, step) in enumerate(FIELDS):
        with columns[i % 2]:
            if key in ("current", "previous"):
                idx = 2 if key == "current" else 1
                default = int(preset[key]) if preset else int(PRESETS[0][key])
                value = st.selectbox(
                    label,
                    options=list(range(4)),
                    index=default,
                    format_func=lambda value: STATES[value],
                    key=f"mvent_{key}",
                )
            else:
                default = preset[key] if preset else PRESETS[0][key]
                value = st.number_input(
                    label,
                    min_value=float(low) if key == "ph" else int(low),
                    max_value=float(high) if key == "ph" else int(high),
                    value=float(default) if key == "ph" else int(default),
                    step=float(step) if key == "ph" else int(step),
                    format="%.2f" if key == "ph" else "%d",
                    key=f"mvent_{key}",
                )
            current_values[key] = value

    if current_values["current"] == 0 and current_values["fio2"] != 21:
        st.caption("For the no-support scenario, set FiO₂ to 21% to match the simulator's input rules.")

    threshold_key = st.select_slider(
        "24-hour alert threshold (source-calibration FPR budget)",
        options=["0.01", "0.025", "0.05"],
        value="0.025",
        format_func=lambda value: {"0.01": "1%", "0.025": "2.5%", "0.05": "5%"}[value],
        key="mvent_threshold",
    )

    if st.button("Run MVENT-TFMoE scenario", type="primary", key="run_mvent"):
        try:
            model = _engine()
            st.session_state["mvent_result"] = model.demo(current_values)
            st.session_state["mvent_signature"] = tuple(current_values.items())
        except Exception as error:
            st.error(f"MVENT-TFMoE inference failed: {error}")

    signature = tuple(current_values.items())
    result = st.session_state.get("mvent_result") if st.session_state.get("mvent_signature") == signature else None
    if result:
        _show_result(result, threshold_key)

    st.markdown("#### Reported evaluation")
    st.caption("Project V147 CPU cohort replay; these are project-reported results, not results from the synthetic scenario above.")
    metrics = pd.DataFrame(
        [
            {"Cohort": "MIMIC-IV · patient-isolated 5-fold", "Patients": 2920, "Windows": 38053, "Known outcomes": 29832, "Transitions": 3742, "AUROC": 0.891, "Average precision": 0.584, "Brier": 0.074},
            {"Cohort": "eICU-CRD · external test", "Patients": 3643, "Windows": 32599, "Known outcomes": 21294, "Transitions": 3070, "AUROC": 0.836, "Average precision": 0.561, "Brier": 0.094},
        ]
    )
    st.dataframe(metrics, hide_index=True, **stretch_width())
    st.caption(
        "Windows repeat within patients. Unknown follow-up is excluded from known-outcome "
        "scoring. External NIV-origin AUROC was 0.645. The local project's small public Demo "
        "cohorts are not presented as primary validation."
    )

    with st.expander("Limits and interpretation"):
        st.write(
            "MVENT uses a device-derived proxy for respiratory-support state. A transition "
            "does not prove a new intubation or treatment effect. The synthetic form builds "
            "a modeled history from a few values and must not be read as a patient-specific "
            "estimate based on measured longitudinal records. The retrospective cohort results "
            "do not establish clinical utility or prospective performance."
        )
        st.write(
            "The model does not provide patient-level SHAP explanations. It returns hourly "
            "transition risk and competing destination probabilities."
        )


def _show_result(result: dict, threshold_key: str) -> None:
    risk = np.asarray(result["hourly_risk"], dtype=float)
    joint = np.asarray(result["hourly_joint"], dtype=float)
    conditional = np.asarray(result["hourly_conditional"], dtype=float)
    horizons = [7, 15, 23]
    labels = ["8 hours", "16 hours", "24 hours"]
    cols = st.columns(3)
    for col, index, label in zip(cols, horizons, labels):
        col.metric(f"First state change by {label}", f"{risk[index]:.1%}")

    threshold = float(result["thresholds"][threshold_key])
    alert = risk[23] >= threshold
    st.write(f"24-hour alert threshold: {threshold:.1%} · scenario threshold met: **{'Yes' if alert else 'No'}**")
    st.caption("The 1%, 2.5%, and 5% choices refer to source-calibration false-positive-rate budgets, not probability cutoffs.")

    curve = pd.DataFrame({"Hour": np.arange(1, 25), "Cumulative first-transition risk": risk})
    st.line_chart(curve, x="Hour", y="Cumulative first-transition risk", y_label="Probability", height=260)

    st.markdown("**Destination conditional on a first change by each horizon**")
    destination_labels = ["No support", "Oxygen", "Noninvasive ventilation", "Invasive ventilation"]
    dest = pd.DataFrame({"Destination": destination_labels})
    for label, index in zip(labels, horizons):
        dest[label] = [f"{value:.1%}" for value in conditional[index]]
    st.dataframe(dest, hide_index=True, **stretch_width())
    st.caption("Conditional destinations are zero when no transition risk has accumulated. Joint destination probabilities sum to the cumulative transition risk.")
    st.caption(f"Checkpoint SHA-256: {result['sha256']} · Parameters: {result['parameters']:,} · Inference: CPU")
