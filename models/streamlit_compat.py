"""Small compatibility helpers for Streamlit's dataframe width API change."""

from packaging.version import Version
import streamlit as st


def stretch_width() -> dict:
    if Version(st.__version__) >= Version("1.49.0"):
        return {"width": "stretch"}
    return {"use_container_width": True}
