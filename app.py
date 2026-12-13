"""Research demonstration app with a small registry for independently packaged models."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.respiratory_support.pipeline import load_bundle  # noqa: E402
from models.respiratory_support.ui import render as render_respiratory_support  # noqa: E402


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

# Each model provides its own loader and renderer. Add another package and registry entry
# here without changing the existing model's preprocessing implementation.
MODEL_REGISTRY = {
    "Next-day respiratory support": {
        "load": load_bundle,
        "render": render_respiratory_support,
        "description": "Estimates the next-day respiratory-support category from daily ICU summaries.",
    },
}

selected_name = st.selectbox("Model", list(MODEL_REGISTRY))
entry = MODEL_REGISTRY[selected_name]
st.caption(entry["description"])
try:
    selected_bundle = entry["load"]()
except FileNotFoundError:
    st.error(
        "The model artifact is missing. Place the trained bundle at "
        "models/respiratory_support/model.joblib. See models/README.md."
    )
except Exception as error:
    st.error(f"Could not load this model artifact: {error}")
else:
    entry["render"](selected_bundle)
