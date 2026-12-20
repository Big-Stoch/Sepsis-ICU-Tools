"""Research demonstration app with a small registry for independently packaged models."""

from pathlib import Path
import sys

import streamlit as st
from models.streamlit_compat import stretch_width

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.respiratory_support.pipeline import load_bundle  # noqa: E402
from models.respiratory_support.ui import render as render_respiratory_support  # noqa: E402
from models.mvent_showcase import render as render_mvent_showcase  # noqa: E402


st.set_page_config(page_title="Sepsis ICU Research Tools", page_icon="🫁", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#eef6f5,#f4f5fb); margin-bottom: 1rem;}
    .hero h1 {margin: 0 0 .35rem 0; color: #173b47;}
    .muted {color: #53666c;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero"><h1>Sepsis ICU Research Tools</h1>'
    '<div class="muted">Research models for studying changing critical-care needs.</div></div>',
    unsafe_allow_html=True,
)
# st.warning(
#     "**Note!** These models are research prototypes only. They are not medical devices and "
#     "must not be used for diagnosis, treatment, triage, or other patient-care decisions. "
#     "They have not been prospectively validated. Always follow qualified clinicians’ guidance. "
#     "This app does not save inputs to a database or file, but processes them during your active "
#     "session. Do not enter sensitive identifying information."
# )

nextday_tab, mvent_tab, evidence_tab = st.tabs(
    ["Next-day XGBoost", "MVENT-TFMoE", "Research results"]
)

with nextday_tab:
    try:
        selected_bundle = load_bundle()
        render_respiratory_support(selected_bundle)
    except FileNotFoundError:
        st.error("The next-day XGBoost artifact is missing. See models/README.md.")
    except Exception as error:
        st.error(f"Could not load the next-day XGBoost model: {error}")

with mvent_tab:
    render_mvent_showcase()

with evidence_tab:
    st.subheader("Next-day XGBoost classifier")
    st.caption("These come from our research in *From Risk to Action*.")
    st.dataframe(
        [
            {"Split": "Internal validation", "Accuracy": 0.675, "Macro AUROC": 0.746, "Severity AUROC": 0.781},
            {"Split": "Internal test", "Accuracy": 0.791, "Macro AUROC": 0.875, "Severity AUROC": 0.895},
            {"Split": "External eICU-CRD", "Accuracy": 0.780, "Macro AUROC": 0.883, "Severity AUROC": 0.923},
        ],
        hide_index=True,
        **stretch_width(),
    )
    st.write(
        "Discrimination was strongest for invasive ventilation and no support, and lower for "
        "noninvasive ventilation. Note that this evaluation is based on real anonymized patient data, unlike this app's manual entries."
    )
    st.divider()
    st.subheader("MVENT-TFMoE")
    st.markdown("#### Reported evaluation")
    st.caption(
        "Here are the project V147 CPU cohort replay. These are research results from real patient data, separate from "
        "synthetic scenarios in the MVENT-TFMoE tab."
    )
    st.dataframe(
        [
            {
                "Cohort": "MIMIC-IV · patient-isolated 5-fold",
                "Patients": 2920,
                "Windows": 38053,
                "Known outcomes": 29832,
                "Transitions": 3742,
                "AUROC": 0.891,
                "Average precision": 0.584,
                "Brier": 0.074,
            },
            {
                "Cohort": "eICU-CRD · external test",
                "Patients": 3643,
                "Windows": 32599,
                "Known outcomes": 21294,
                "Transitions": 3070,
                "AUROC": 0.836,
                "Average precision": 0.561,
                "Brier": 0.094,
            },
        ],
        hide_index=True,
        **stretch_width(),
    )
    st.caption(
        "Windows repeat within patients, and unknown follow-up is excluded. External NIV-origin AUROC was 0.645."
    )
    with st.expander("Definitions"):
        st.write(
            "Sepsis is life-threatening organ dysfunction caused by a dysregulated response "
            "to infection. The respiratory-support classes are no recorded support, oxygen, "
            "noninvasive ventilation, and invasive ventilation. No recorded support does not "
            "mean that a patient is well or does not need care."
        )
