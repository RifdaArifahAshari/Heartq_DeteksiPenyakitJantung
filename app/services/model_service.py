import os
import joblib
import numpy as np
import pandas as pd
from flask import current_app


# ── Konstanta kolom (sesuai dataset heart_cleveland_upload.csv) ───
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURE_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


# ── Singleton loader ──────────────────────────────────────────────────────────
_pipeline = None
_metadata = None


def _get_model_dir() -> str:
    return os.path.join(current_app.root_path, "static", "models")


def load_model():
    global _pipeline, _metadata

    model_dir     = _get_model_dir()
    pipeline_path = os.path.join(model_dir, "salary_prediction_model.pkl") # using same filename so other logic works
    metadata_path = os.path.join(model_dir, "model_metadata.pkl")

    if not os.path.exists(pipeline_path):
        raise FileNotFoundError(
            f"Model tidak ditemukan: {pipeline_path}\n"
            "Pastikan file .pkl sudah ada di app/static/models/"
        )
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata tidak ditemukan: {metadata_path}")

    _pipeline = joblib.load(pipeline_path)
    _metadata = joblib.load(metadata_path)
    current_app.logger.info("✅ Heart disease prediction model loaded successfully.")


def get_metadata() -> dict:
    if _metadata is None:
        load_model()
    return _metadata


def get_pipeline():
    if _pipeline is None:
        load_model()
    return _pipeline


# ── Validasi input ────────────────────────────────────────────────────────────
class PredictionInputError(ValueError):
    pass


def validate_input(form_data: dict) -> dict:
    errors = []
    cleaned = {}

    for col in FEATURE_COLUMNS:
        val = form_data.get(col, "").strip()
        if not val:
            errors.append(f"'{col}' tidak boleh kosong.")
        else:
            try:
                cleaned[col] = float(val)
            except ValueError:
                errors.append(f"'{col}' harus berupa angka.")

    if errors:
        raise PredictionInputError(" | ".join(errors))

    return cleaned


# ── Core prediction ───────────────────────────────────────────────────────────
def predict_salary(form_data: dict) -> dict:
    result = {
        "success":       False,
        "prediction":    None,
        "formatted":     "",
        "problem_type":  "",
        "input_summary": {},
        "error":         None,
    }

    try:
        cleaned  = validate_input(form_data)
        meta     = get_metadata()
        pipeline = get_pipeline()

        feature_cols = meta.get("feature_columns", FEATURE_COLUMNS)
        input_df = pd.DataFrame([{col: cleaned.get(col) for col in feature_cols}])

        raw_pred     = pipeline.predict(input_df)[0]
        problem_type = meta.get("problem_type", "classification")

        prediction_val = int(raw_pred)
        if prediction_val == 1:
            formatted = "Tinggi (Terdeteksi Penyakit Jantung)"
        else:
            formatted = "Rendah (Sehat)"

        result.update({
            "success":       True,
            "prediction":    prediction_val,
            "formatted":     formatted,
            "problem_type":  problem_type,
            "input_summary": cleaned,
        })

    except PredictionInputError as e:
        result["error"] = str(e)
    except FileNotFoundError as e:
        current_app.logger.error(f"Model file error: {e}")
        result["error"] = "Model belum tersedia. Hubungi administrator."
    except Exception as e:
        current_app.logger.exception(f"Prediction error: {e}")
        result["error"] = f"Terjadi kesalahan saat prediksi: {str(e)}"

    return result


# ── Helpers untuk template / dropdown ────────────────────────────────────────
def get_field_options() -> dict:
    return {
        "sex": ["0 (Female)", "1 (Male)"],
        "cp": ["0 (Typical Angina)", "1 (Atypical Angina)", "2 (Non-anginal Pain)", "3 (Asymptomatic)"],
        "fbs": ["0 (False)", "1 (True)"],
        "restecg": ["0 (Normal)", "1 (ST-T wave abnormality)", "2 (Left ventricular hypertrophy)"],
        "exang": ["0 (No)", "1 (Yes)"],
        "slope": ["0 (Upsloping)", "1 (Flat)", "2 (Downsloping)"],
        "thal": ["0 (Normal)", "1 (Fixed defect)", "2 (Reversable defect)"],
    }


def get_model_info() -> dict:
    try:
        meta = get_metadata()
        return {
            "problem_type":         meta.get("problem_type", "N/A"),
            "feature_columns":      meta.get("feature_columns", []),
            "numeric_features":     meta.get("numeric_features", []),
            "categorical_features": meta.get("categorical_features", []),
            "target_column":        meta.get("target_column", "condition"),
            "model_loaded":         _pipeline is not None,
        }
    except Exception:
        return {"model_loaded": False}