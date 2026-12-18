# Sepsis ICU Tools

This repository hosts research tools for exploring models developed from ICU electronic health record data. The Streamlit app is structured so each model can keep its own preprocessing pipeline and artifact.

## Start the app

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app presents two related research models. The next-day XGBoost model predicts one of four support categories from daily summaries and provides a patient-level SHAP waterfall. MVENT-TFMoE uses the included PyTorch checkpoint to estimate hourly risk of a first observed state change and its possible destination. Its interactive inputs generate a synthetic 72-hour history, clearly labeled as a scenario demonstration.

## Research and safety

This is an educational/research prototype. It is not intended for diagnosis, treatment, triage, or other clinical decisions, and its predictions should not guide patient care. The model has not been prospectively validated. Do not enter patient-identifying or protected health information into the app.

The app includes brief study results and limitations for both models. The local MVENT batch ROC demonstrations on small public cohorts are omitted from the main reviewer flow; manuscript/replay results are identified separately from scenario output. Model details and checkpoint provenance are in [models/README.md](models/README.md).

## Adding another model

1. Add a package under `models/<model_name>/` with a loader and preprocessing/inference functions.
2. Add the model to `MODEL_REGISTRY` in `app.py`.
3. Add the matching input form and result renderer, keeping preprocessing alongside the artifact.
4. Document the training cohort, target, validation, limitations, and artifact provenance in that model folder.

The original research files are kept in the parent project folder and are not copied into this app repository. See the project papers and source notebooks there for the study context.
