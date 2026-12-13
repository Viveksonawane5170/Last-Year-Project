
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
import sys

import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object
from src.components.data_transformation import clean_text


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATHS = {

    "mental_health": {
        "model": os.path.join(
            "models",
            "mental_health",
            "best_model.pkl"
        ),

        "preprocessor": os.path.join(
            "models",
            "mental_health",
            "vectorizer.pkl"
        ),
    },

    "stroke": {
        "model": os.path.join(
            "models",
            "stroke",
            "best_model.pkl"
        ),

        "preprocessor": os.path.join(
            "models",
            "stroke",
            "preprocessor.pkl"
        ),
    },

    "diabetes": {
        "model": os.path.join(
            "models",
            "diabetes",
            "best_model.pkl"
        ),

        "preprocessor": os.path.join(
            "models",
            "diabetes",
            "preprocessor.pkl"
        ),
    },
}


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

            saved_model = load_object(paths["model"])

            preprocessor = load_object(
                paths["preprocessor"]
            )

            threshold = 0.50
            model_name = "Standard Model"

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


    # ========================================================
    # MENTAL HEALTH
    # ========================================================

    def predict_mental_health(self, text: str):

        try:

            (
                model,
                vectorizer,
                threshold,
                model_name
            ) = self._load("mental_health")

            cleaned = clean_text(text)

            X = vectorizer.transform([cleaned])

            prediction = model.predict(X)[0]

            confidence = None

            if hasattr(model, "predict_proba"):

                confidence = float(
                    max(model.predict_proba(X)[0])
                )

            return {
                "prediction": prediction,
                "confidence": confidence
            }

        except Exception as e:

            raise CustomException(e, sys)


    # ========================================================
    # STROKE
    # ========================================================

    def predict_stroke(self, input_dict: dict):

        try:

            (
                model,
                preprocessor,
                threshold,
                model_name
            ) = self._load("stroke")

            # Convert input into DataFrame
            df = pd.DataFrame([input_dict])

            # Apply preprocessing
            X = preprocessor.transform(df)

            if hasattr(X, "toarray"):
                X = X.toarray()

            # --------------------------------------------
            # Probability-based prediction
            # --------------------------------------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(X)[0]

                positive_probability = float(
                    probabilities[1]
                )

                # Use optimized threshold
                prediction = int(
                    positive_probability >= threshold
                )

                confidence = float(
                    probabilities[prediction]
                )

            else:

                prediction = int(model.predict(X)[0])

                confidence = None

            return {
                "prediction": prediction,
                "confidence": confidence
            }

        except Exception as e:

            raise CustomException(e, sys)


    # ========================================================
    # DIABETES
    # ========================================================

    def predict_diabetes(self, input_dict: dict):

        try:

            (
                model,
                preprocessor,
                threshold,
                model_name
            ) = self._load("diabetes")

            # Convert Flask input into DataFrame
            df = pd.DataFrame([input_dict])

            # Apply preprocessing
            X = preprocessor.transform(df)

            if hasattr(X, "toarray"):
                X = X.toarray()

            # --------------------------------------------
            # Probability-based prediction
            # --------------------------------------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(X)[0]

                positive_probability = float(
                    probabilities[1]
                )

                prediction = int(
                    positive_probability >= threshold
                )

                confidence = (
                    positive_probability
                    if prediction == 1
                    else float(probabilities[0])
                )

            else:

                prediction = int(model.predict(X)[0])

                confidence = None

                positive_probability = None

            return {

                "prediction": prediction,

                "confidence": confidence,

                "probability": positive_probability,

                "threshold": threshold,

                "model_name": model_name
            }

        except Exception as e:

            raise CustomException(e, sys)


# ============================================================
# CUSTOM DATA HELPER
# ============================================================

class CustomData:

    def __init__(self, **kwargs):

        self.data = kwargs

    def to_dict(self):

        return self.data
