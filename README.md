# Sepsis ICU Tools

This repository hosts research tools for exploring models developed from ICU electronic health record data. The Streamlit app is structured so each model can keep its own preprocessing pipeline and artifact.

## Start the app

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The first model estimates next-day respiratory-support category from up to fourteen consecutive ICU-day summaries. It also creates a patient-level SHAP waterfall explanation when the dependency and model support it.

## Research and safety

This is an educational/research prototype. It is not intended for diagnosis, treatment, triage, or other clinical decisions, and its predictions should not guide patient care. The model has not been prospectively validated. Do not enter patient-identifying or protected health information into the app.

The app defines sepsis and the respiratory-support categories under “About sepsis and respiratory support.” Model input units and the reconstruction details are in [models/README.md](models/README.md).

## Adding another model

1. Add a package under `models/<model_name>/` with a loader and preprocessing/inference functions.
2. Add the model to `MODEL_REGISTRY` in `app.py`.
3. Add the matching input form and result renderer, keeping preprocessing alongside the artifact.
4. Document the training cohort, target, validation, limitations, and artifact provenance in that model folder.

The original research files are kept in the parent project folder and are not copied into this app repository. See the project papers and source notebooks there for the study context.
