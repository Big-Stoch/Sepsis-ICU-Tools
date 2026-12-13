"""Feature construction and loading for next-day respiratory-support prediction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = PACKAGE_DIR / "model.joblib"

CLASS_DISPLAY = {
    "InvasiveVent": "Invasive ventilation",
    "NonInvasiveVent": "Noninvasive ventilation",
    "Oxygen": "Supplemental oxygen",
    "NoRespiratorySupport": "No respiratory support recorded",
}

# Daily summaries expected by the model. This matches the source study's selected
# feature bases; all trend and rolling features are built below from these values.
DAILY_INPUTS = [
    {"key": "respiratory_rate_spontaneous_mean", "label": "Spontaneous respiratory rate (mean)", "help": "Breaths/min", "min": 0, "max": 100, "step": 1, "format": "%.0f"},
    {"key": "respiratory_rate_spontaneous_min", "label": "Spontaneous respiratory rate (minimum)", "help": "Breaths/min", "min": 0, "max": 100, "step": 1, "format": "%.0f"},
    {"key": "respiratory_rate_spontaneous_max", "label": "Spontaneous respiratory rate (maximum)", "help": "Breaths/min", "min": 0, "max": 100, "step": 1, "format": "%.0f"},
    {"key": "plateau_pressure_min", "label": "Plateau pressure (minimum)", "help": "cm H₂O", "min": 0, "max": 100},
    {"key": "plateau_pressure_mean", "label": "Plateau pressure (mean)", "help": "cm H₂O", "min": 0, "max": 100},
    {"key": "plateau_pressure_max", "label": "Plateau pressure (maximum)", "help": "cm H₂O", "min": 0, "max": 100},
    {"key": "tidal_volume_set_min", "label": "Set tidal volume (minimum)", "help": "mL", "min": 0, "max": 3000},
    {"key": "tidal_volume_set_mean", "label": "Set tidal volume (mean)", "help": "mL", "min": 0, "max": 3000},
    {"key": "tidal_volume_set_max", "label": "Set tidal volume (maximum)", "help": "mL", "min": 0, "max": 3000},
    {"key": "fio2_min", "label": "FiO₂ (minimum)", "help": "Percent, 21–100 (enter 40 for 40%)", "min": 21, "max": 100},
    {"key": "fio2_max", "label": "FiO₂ (maximum)", "help": "Percent, 21–100 (enter 40 for 40%)", "min": 21, "max": 100},
    {"key": "minute_volume_max", "label": "Minute ventilation (maximum)", "help": "L/min", "min": 0, "max": 100},
    {"key": "respiratory_rate_total_max", "label": "Total respiratory rate (maximum)", "help": "Breaths/min", "min": 0, "max": 100, "step": 1, "format": "%.0f"},
    {"key": "respiratory_rate_total_min", "label": "Total respiratory rate (minimum)", "help": "Breaths/min", "min": 0, "max": 100, "step": 1, "format": "%.0f"},
    {"key": "spo2_min", "label": "SpO₂ (minimum)", "help": "Percent, 0–100", "min": 0, "max": 100},
    {"key": "pCO2_max", "label": "PaCO₂ (maximum)", "help": "mmHg", "min": 0, "max": 200},
    {"key": "respiratory_rate_set_min", "label": "Set respiratory rate (minimum)", "help": "Breaths/min", "min": 0, "max": 100, "step": 1, "format": "%.0f"},
    {"key": "respiratory_rate_set_max", "label": "Set respiratory rate (maximum)", "help": "Breaths/min", "min": 0, "max": 100, "step": 1, "format": "%.0f"},
    {"key": "Trach", "label": "Tracheostomy present", "help": "0 = no, 1 = yes", "min": 0, "max": 1, "step": 1, "format": "%.0f"},
]

FEATURE_NAMES = [
    "respiratory_rate_spontaneous_mean_roll7_slope",
    "plateau_pressure_min_roll3_std",
    "tidal_volume_set_min",
    "fio2_max",
    "plateau_pressure_mean",
    "respiratory_rate_spontaneous_min_roll3_std",
    "Trach",
    "respiratory_rate_spontaneous_min_roll4_std",
    "minute_volume_max",
    "respiratory_rate_total_max_diff1",
    "tidal_volume_set_min_roll4_slope",
    "spo2_min_roll3_mean",
    "spo2_min_roll4_mean",
    "respiratory_rate_total_min_diff1",
    "respiratory_rate_spontaneous_mean_roll2_std",
    "plateau_pressure_min_diff1",
    "tidal_volume_set_max_roll7_slope",
    "fio2_min_diff1",
    "pCO2_max_roll7_std",
    "respiratory_rate_set_min_roll7_slope",
    "tidal_volume_set_mean_ema3",
    "tidal_volume_set_max_roll4_slope",
    "tidal_volume_set_mean_roll4_slope",
    "tidal_volume_set_mean_roll7_slope",
    "respiratory_rate_spontaneous_max",
    "plateau_pressure_max",
    "respiratory_rate_spontaneous_max_roll2_std",
    "tidal_volume_set_min_roll7_std",
    "respiratory_rate_spontaneous_min_diff1",
    "respiratory_rate_set_max",
]


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not ARTIFACT_PATH.is_file():
        raise FileNotFoundError(ARTIFACT_PATH)
    bundle = joblib.load(ARTIFACT_PATH)
    config = json.loads((PACKAGE_DIR / "inference_scaling.json").read_text(encoding="utf-8"))
    bundle["training_medians"] = config["daily_medians"]
    bundle["derived_feature_medians"] = {name: values["median"] for name, values in config["params"].items()}
    bundle["scaling_params"] = config["params"]
    bundle["model_version"] = "original-best-any-xgboost"
    bundle["training_source"] = "Original best_any_model_respiratory_multiclass_tplus1.pkl joblib bundle"
    bundle["artifact_note"] = config["artifact_note"]
    return bundle


def build_model_features(patient_days: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, str]:
    """Recreate the selected causal time-series features for a single ICU stay."""
    data = patient_days.copy()
    data = data.sort_values("ICU day").reset_index(drop=True)
    if data["ICU day"].diff().dropna().ne(1).any():
        raise ValueError("Enter consecutive ICU days with no gaps; use the actual ICU day number.")

    raw_columns = [item["key"] for item in DAILY_INPUTS]
    raw = pd.DataFrame(index=data.index)
    medians = bundle["training_medians"]
    for column in raw_columns:
        values = pd.to_numeric(data[column], errors="coerce")
        missing_before = int(values.isna().sum())
        values = values.ffill()
        if values.isna().any():
            values = values.fillna(float(medians[column]))
        raw[column] = values.astype(float)

    engineered = pd.DataFrame(index=raw.index)
    engineered[raw_columns] = raw
    for column in raw_columns:
        series = raw[column]
        engineered[f"{column}_diff1"] = series.diff()
        for window in (2, 3, 4, 7):
            min_periods = max(2, int(np.ceil(window / 2)))
            rolling = series.rolling(window=window, min_periods=min_periods)
            engineered[f"{column}_roll{window}_mean"] = rolling.mean()
            engineered[f"{column}_roll{window}_std"] = rolling.std(ddof=0)
            engineered[f"{column}_roll{window}_slope"] = series.diff(window) / (window - 1)
        engineered[f"{column}_ema3"] = series.ewm(span=3, adjust=False).mean()
        engineered[f"{column}_ema7"] = series.ewm(span=7, adjust=False).mean()

    features = engineered.loc[[engineered.index[-1]], FEATURE_NAMES].copy()
    # The saved estimator was trained on imputed, standardized selected features.
    # The original 3064-column KNN inputs are unavailable at bedside form time, so
    # only missing selected values use the corresponding training median here.
    for name in FEATURE_NAMES:
        features[name] = features[name].fillna(bundle["derived_feature_medians"][name])
        scaler = bundle["scaling_params"][name]
        features[name] = (features[name] - scaler["mean"]) / scaler["scale"]
    n_original_missing = int(data[raw_columns].isna().sum().sum())
    note = (
        f"Prediction uses the latest entered ICU day (day {int(data['ICU day'].iloc[-1])}) and the preceding "
        f"{len(data) - 1} entered day(s). {n_original_missing} blank cell(s) were handled by forward fill, "
        "then by the saved training-set median if there was no previous value."
    )
    return features, note


def explain_prediction(bundle: dict, features: pd.DataFrame, class_name: str):
    """Return per-class SHAP values and base values for a single observation."""
    import shap

    model = bundle["model"]
    explainer = shap.TreeExplainer(model)
    raw_values = explainer.shap_values(features.loc[:, FEATURE_NAMES])
    base_values = np.asarray(explainer.expected_value)
    if isinstance(raw_values, list):
        values = [np.asarray(value)[0] for value in raw_values]
    else:
        array = np.asarray(raw_values)
        if array.ndim == 3 and array.shape[0] == 1:
            values = [array[0, :, i] for i in range(array.shape[2])]
        elif array.ndim == 3 and array.shape[1] == 1:
            values = [array[:, 0, i] for i in range(array.shape[2])]
        else:
            raise ValueError(f"Unsupported SHAP output shape: {array.shape}")
    if base_values.ndim == 0:
        base_values = np.repeat(base_values, len(values))
    return values, base_values
