# Model registry

Each model has its own folder with an inference pipeline and a serialized artifact. The Streamlit model selector is defined in the `MODEL_REGISTRY` near the top of `app.py`; add future models there with a loader, description, and an input/output section.

## Next-day respiratory support

- `respiratory_support/model.joblib` is the original runnable XGBoost joblib bundle.
- `respiratory_support/inference_scaling.json` stores the selected feature scaling and training medians needed by the app.
- `respiratory_support/pipeline.py` builds the selected rolling, delta, and exponential-moving-average features from up to fourteen consecutive daily summaries. It applies causal forward fill, then the stored training-set median when no previous value exists.

### Artifact provenance

The source files are valid **joblib** bundles. They also happen to be readable by `pickle.load` as an internal class-name array, which is not the complete object; use `joblib.load`. The app uses the original `best_any_model_respiratory_multiclass_tplus1.pkl` bundle, which contains the fitted XGBoost estimator (804 trees), class names, and label encoder.

The model expects the 30 selected features after the saved scaling step. The scaler and KNN imputer files operate on 3,064 features, while the app's form collects the 19 daily source variables needed to derive the selected 30. The feature scaling was matched against the raw and scaled saved training matrices (the affine mapping matches to numerical precision). If a derived feature remains missing, the app uses that feature's training median; this can differ from the original 3,064-feature KNN imputation. With complete daily inputs and enough consecutive days, the selected features are available and receive the recovered scaling. The original fitted estimator is used; no retraining was performed.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The form accepts daily summary values for each ICU day, and predicts the category for the day after the last entered day. The SHAP waterfall explains the predicted category's model output for that input; it is an association-based model explanation, not a causal or clinical explanation.

The paper reports that its original XGBoost model was developed using MIMIC-IV and evaluated on an independent eICU-CRD cohort. It reports weaker detection for noninvasive ventilation than for invasive ventilation and no-support states. Those results describe the paper's evaluation pipeline; this app's manual-entry preprocessing should be independently checked against the original inference pipeline before using the published metrics as app performance.
