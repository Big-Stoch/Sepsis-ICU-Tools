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
st.warning(
    "Research prototype only. This model is not a medical device and is not for diagnosis, "
    "triage, treatment choices, or real-time patient care. It has not been prospectively "
    "validated. Never use its output in place of a qualified clinician. Do not enter names, "
    "dates of birth, medical-record numbers, or other identifying information."
)

overview_tab, nextday_tab, mvent_tab, evidence_tab = st.tabs(
    ["Overview", "Next-day model", "MVENT-TFMoE", "Evidence"]
)

with overview_tab:
    st.subheader("Two models, two prediction horizons")
    st.write(
        "Both projects study respiratory support in critical care. The first model predicts "
        "the next day’s support category. MVENT-TFMoE models the timing and destination of a "
        "first support-state change during the next 24 hours."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("### Next-day classifier")
        st.write("Four categories · Daily summaries · Patient-level SHAP for an entered scenario")
        st.caption("Interactive in this app")
    with right:
        st.markdown("### MVENT-TFMoE")
        st.write("Hourly transition risk · 8/16/24-hour horizons · First destination probabilities")
        st.caption("Interactive synthetic scenario powered by the included .pth checkpoint")
    st.markdown(
        "Use the tabs to try the next-day model, review MVENT-TFMoE’s design, or compare "
        "the reported evaluation results. The MVENT output is not a finer class label from "
        "the first model; it answers a related but different time-to-transition question."
    )

with nextday_tab:
    st.caption("Four-class estimate for the day after the last entered day.")
    try:
        selected_bundle = load_bundle()
        render_respiratory_support(selected_bundle)
    except FileNotFoundError:
        st.error("The next-day model artifact is missing. See models/README.md.")
    except Exception as error:
        st.error(f"Could not load the next-day model: {error}")

with mvent_tab:
    render_mvent_showcase()

with evidence_tab:
    st.subheader("Reported results for the next-day classifier")
    st.caption("Reported in *From Risk to Action*; not a fresh evaluation of the manual-entry app.")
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
        "The paper reports stronger discrimination for invasive ventilation and no support "
        "than for noninvasive ventilation. These are study-level results; the public app’s "
        "manual-entry pipeline has not been independently revalidated."
    )
    st.divider()
    st.subheader("How to read the MVENT-TFMoE results")
    st.write(
        "MVENT scores a first observed support-state transition, with unknown follow-up left "
        "unknown. Its patient-isolated MIMIC folds and external eICU results are summarized "
        "in the MVENT-TFMoE tab. The local project also contains an in-sample fit replay and "
        "ROC points from small public demo cohorts; those are not presented as primary "
        "validation evidence here."
    )
    st.info(
        "Both models are retrospective research prototypes. Neither is validated for clinical decisions."
    )
