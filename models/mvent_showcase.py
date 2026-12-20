"""Interactive, clearly labeled synthetic scenario interface for MVENT-TFMoE."""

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
        "Estimates whether the current respiratory-support state will first change within "
        "24 hours, when the change may occur, and its possible destination."
    )
    st.info(
        "After you enter the starting values and click the button, the app builds a synthetic "
        "72-hour history for testing, then runs the included .pth checkpoint. It does not "
        "analyze real patient histories."
    )

    with st.expander("Model design", expanded=False):
        st.markdown(
            "A GRU and two-layer Transformer process the 72-hour sequence. A learned gate "
            "combines four expert networks, while separate heads estimate when the first "
            "observed support-state change may occur and its destination. The hourly estimates "
            "are combined into cumulative risks by 8, 16, and 24 hours."
        )
    st.caption(
        "Support categories are inferred from recorded device and treatment data, so they are "
        "proxies for the care delivered. A change is a shift in the recorded support category; "
        "by itself, it does not show that the patient worsened or was newly intubated."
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
    st.caption("Destination probabilities are conditional on a transition having occurred.")
