
"""
Prediction Pipeline

Single interface between Flask application and trained models.

Modules:
1. Mental Health
2. Stroke
3. Diabetes

The Flask application should call only this pipeline.
"""

import os
import re
import sys

import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object
from src.components.data_transformation import clean_text

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATHS = {

    "mental_health": {
        "model": os.path.join(
            PROJECT_ROOT,
            "models",
            "mental_health",
            "best_model.pkl"
        ),

        "preprocessor": os.path.join(
            PROJECT_ROOT,
            "models",
            "mental_health",
            "vectorizer.pkl"
        ),
    },

    "stroke": {
        "model": os.path.join(
            PROJECT_ROOT,
            "models",
            "stroke",
            "best_model.pkl"
        ),

        "preprocessor": os.path.join(
            PROJECT_ROOT,
            "models",
            "stroke",
            "preprocessor.pkl"
        ),
    },

    "diabetes": {
        "model": os.path.join(
            PROJECT_ROOT,
            "models",
            "diabetes",
            "best_model.pkl"
        ),

        "preprocessor": os.path.join(
            PROJECT_ROOT,
            "models",
            "diabetes",
            "preprocessor.pkl"
        ),
    },
}


# ============================================================
# EXPECTED FEATURE SCHEMAS
# ============================================================

FEATURE_SCHEMAS = {
    "diabetes": {
        "Pregnancies": {"type": "int", "min": 0, "allow_nan": False},
        "Glucose": {"type": "float", "min": 0.0, "allow_nan": False},
        "BloodPressure": {"type": "float", "min": 0.0, "allow_nan": False},
        "SkinThickness": {"type": "float", "min": 0.0, "allow_nan": True},
        "Insulin": {"type": "float", "min": 0.0, "allow_nan": True},
        "BMI": {"type": "float", "min": 0.0, "allow_nan": False},
        "DiabetesPedigreeFunction": {"type": "float", "min": 0.0, "allow_nan": False},
        "Age": {"type": "int", "min": 0, "allow_nan": False},
    },
    "stroke": {
        "age": {"type": "float", "min": 0.0, "max": 120.0, "allow_nan": False},
        "avg_glucose_level": {"type": "float", "min": 0.0, "allow_nan": False},
        "bmi": {"type": "float", "min": 0.0, "allow_nan": True},
        "gender": {"type": "str"},
        "hypertension": {"type": "int", "allowed": {0, 1}},
        "heart_disease": {"type": "int", "allowed": {0, 1}},
        "ever_married": {"type": "str"},
        "work_type": {"type": "str"},
        "Residence_type": {"type": "str"},
        "smoking_status": {"type": "str"},
    },
}


def _coerce_feature_value(name: str, value, spec: dict):
    """Validate and coerce a single prediction input feature."""
    ftype = spec["type"]

    if ftype == "str":
        if value is None or not isinstance(value, str) or not value.strip():
            raise ValueError(f"Feature '{name}' must be a non-empty string.")
        return value.strip()

    is_missing = value is None or (isinstance(value, float) and np.isnan(value)) or (
        isinstance(value, str) and value.strip() == ""
    )
    if is_missing:
        if spec.get("allow_nan", False):
            return np.nan
        raise ValueError(f"Feature '{name}' cannot be missing.")

    if isinstance(value, bool):
        raise ValueError(f"Feature '{name}' must be numeric, not boolean.")

    try:
        num = int(value) if ftype == "int" and isinstance(value, (int, np.integer)) else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Feature '{name}' must be a valid {ftype}, got {value!r}.") from exc

    if not np.isfinite(num):
        raise ValueError(f"Feature '{name}' must be finite, got {value!r}.")

    if ftype == "int":
        if float(num) != int(num):
            raise ValueError(f"Feature '{name}' must be an integer, got {value!r}.")
        num = int(num)

    if "min" in spec and num < spec["min"]:
        raise ValueError(f"Feature '{name}' must be >= {spec['min']}, got {num}.")
    if "max" in spec and num > spec["max"]:
        raise ValueError(f"Feature '{name}' must be <= {spec['max']}, got {num}.")
    if "allowed" in spec and num not in spec["allowed"]:
        raise ValueError(f"Feature '{name}' must be one of {sorted(spec['allowed'])}, got {num}.")

    return num


# ============================================================
# PREDICT PIPELINE
# ============================================================

class PredictPipeline:

    def __init__(self):

        # Models are loaded only once
        # and then kept in memory.
        self._cache = {}


    # ========================================================
    # LOAD MODEL + PREPROCESSOR
    # ========================================================

    def _load(self, module_name):

        if module_name not in self._cache:

            if module_name not in MODEL_PATHS:
                raise ValueError(
                    f"Unknown module: {module_name}"
                )

            paths = MODEL_PATHS[module_name]

            if not os.path.isfile(paths["model"]):
                raise FileNotFoundError(
                    f"Model file not found: {paths['model']}. "
                    f"Train the {module_name} module first."
                )

            saved_model = load_object(paths["model"])

            threshold = 0.50
            model_name = "Standard Model"

            # Mental Health saves a complete sklearn Pipeline (TF-IDF + classifier)
            # inside best_model.pkl, so no external vectorizer.pkl is needed.
            if (
                module_name == "mental_health"
                and not os.path.isfile(paths["preprocessor"])
            ):
                if not (
                    hasattr(saved_model, "named_steps")
                    and hasattr(saved_model, "predict")
                ):
                    raise FileNotFoundError(
                        f"Preprocessor file not found: {paths['preprocessor']}. "
                        f"Train the {module_name} module first."
                    )
                preprocessor = None
                model = saved_model
                threshold = None
                classifier_step = saved_model.named_steps.get("classifier", saved_model)
                model_name = type(classifier_step).__name__

            else:
                if not os.path.isfile(paths["preprocessor"]):
                    raise FileNotFoundError(
                        f"Preprocessor file not found: {paths['preprocessor']}. "
                        f"Train the {module_name} module first."
                    )

                preprocessor = load_object(
                    paths["preprocessor"]
                )

                if not hasattr(preprocessor, "transform"):
                    raise RuntimeError(
                        f"Invalid preprocessor artifact at '{paths['preprocessor']}': "
                        f"expected an object with .transform(), got {type(preprocessor).__name__}. "
                        f"Please re-run training/optimization for {module_name}."
                    )

                # ------------------------------------------------
                # DIABETES OPTIMIZED MODEL
                # ------------------------------------------------

                if (
                    module_name == "diabetes"
                    and isinstance(saved_model, dict)
                    and "model" in saved_model
                ):

                    model = saved_model["model"]

                    threshold = float(
                        saved_model.get("threshold", 0.50)
                    )

                    model_name = saved_model.get(
                        "model_name",
                        "Unknown"
                    )

                # ------------------------------------------------
                # STROKE OPTIMIZED MODEL
                # ------------------------------------------------
                # ThresholdClassifier stores:
                # self.model
                # self.threshold
                # ------------------------------------------------

                elif (
                    module_name == "stroke"
                    and hasattr(saved_model, "threshold")
                    and hasattr(saved_model, "model")
                ):

                    model = saved_model.model

                    threshold = float(
                        saved_model.threshold
                    )

                    model_name = "Optimized Stroke Model"

                else:

                    model = saved_model

            if not hasattr(model, "predict") and not hasattr(model, "predict_proba"):
                raise RuntimeError(
                    f"Invalid model artifact at '{paths['model']}': "
                    f"expected predict/predict_proba, got {type(model).__name__}."
                )

            self._cache[module_name] = (
                model,
                preprocessor,
                threshold,
                model_name
            )

            logging.info(
                f"[{module_name}] Model and preprocessor loaded. "
                f"Threshold: {threshold}"
            )

        return self._cache[module_name]

    def _validate_and_build_dataframe(self, module_name: str, input_dict: dict) -> pd.DataFrame:
        if not isinstance(input_dict, dict):
            raise ValueError(f"Expected dict input for {module_name}, got {type(input_dict).__name__}.")

        schema = FEATURE_SCHEMAS[module_name]
        missing = [col for col in schema if col not in input_dict]
        if missing:
            raise ValueError(f"Missing required features for {module_name}: {missing}")

        cleaned_row = {
            col: _coerce_feature_value(col, input_dict[col], spec)
            for col, spec in schema.items()
        }
        return pd.DataFrame([cleaned_row], columns=list(schema.keys()))

    def _predict_tabular(self, module_name: str, input_dict: dict):
        try:
            df = self._validate_and_build_dataframe(module_name, input_dict)
            model, preprocessor, threshold, model_name = self._load(module_name)

            X = preprocessor.transform(df)
            if hasattr(X, "toarray"):
                X = X.toarray()

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X)[0]
                positive_probability = float(probabilities[1])
                prediction = int(positive_probability >= threshold)
                confidence = float(probabilities[prediction])
            else:
                prediction = int(model.predict(X)[0])
                confidence = None
                positive_probability = None

            return {
                "prediction": prediction,
                "confidence": confidence,
                "probability": positive_probability,
                "threshold": threshold,
                "model_name": model_name,
            }
        except Exception as e:
            raise CustomException(e, sys) from e


    # ========================================================
    # MENTAL HEALTH
    # ========================================================

    def predict_mental_health(self, text: str):

        try:

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Please enter non-empty text for Mental Health prediction.")

            cleaned = clean_text(text)
            if not cleaned or not re.search(r"[a-z0-9]", cleaned):
                raise ValueError("Input text does not contain valid analyzable words.")

            (
                model,
                vectorizer,
                threshold,
                model_name
            ) = self._load("mental_health")

            X_input = [cleaned] if vectorizer is None else vectorizer.transform([cleaned])

            prediction = str(model.predict(X_input)[0])

            confidence = None

            if hasattr(model, "predict_proba"):

                confidence = float(
                    np.max(model.predict_proba(X_input)[0])
                )

            return {
                "prediction": prediction,
                "confidence": confidence
            }

        except Exception as e:

            raise CustomException(e, sys) from e


    # ========================================================
    # STROKE
    # ========================================================

    def predict_stroke(self, input_dict: dict):
        return self._predict_tabular("stroke", input_dict)


    # ========================================================
    # DIABETES
    # ========================================================

    def predict_diabetes(self, input_dict: dict):
        return self._predict_tabular("diabetes", input_dict)


# ============================================================
# CUSTOM DATA HELPER
# ============================================================

class CustomData:

    def __init__(self, **kwargs):

        self.data = kwargs

    def to_dict(self):

        return self.data
