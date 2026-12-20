# Sepsis ICU Tools

By **Forest Young** · [GitHub repository](https://github.com/Big-Stoch/Sepsis-ICU-Tools)

A Streamlit research showcase for two ICU respiratory-support models:

- **Next-day XGBoost classifier:** predicts one of four support categories from daily summaries and provides class scores with a patient-level SHAP explanation.
- **MVENT-TFMoE:** estimates the timing and destination of a first observed support-state change. Its interactive form uses a synthetic 72-hour history, not a real patient record.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

## Research use

These are retrospective research models, not tools for diagnosis, triage, treatment, or patient care. They have not been prospectively validated. Do not enter identifying patient information.

## Project layout

- `app.py` — Streamlit pages and reported results.
- `models/respiratory_support/` — next-day XGBoost model, preprocessing, and SHAP interface.
- `models/mvent_tfmoe/` — MVENT inference code and checkpoint.
- `models/mvent_synthetic_examples.json` — synthetic MVENT scenario examples; these are not held-out test cases.
- `test_examples/` — held-out examples for the next-day XGBoost classifier.
