"""
Data Transformation component.
Tabular modules (stroke, diabetes) get impute+encode+scale pipelines.
The text module (mental_health) gets a text-cleaning + TF-IDF pipeline.
One file, branching by module — instead of 3 separate files.
"""

import html
import os
import re
import sys
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
NON_TEXT_RE = re.compile(r"[^a-z0-9\s'!?]")
MULTI_PUNCT_RE = re.compile(r"([!?])\1+")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize Unicode (NFKC), unescape HTML entities, and standardize whitespace."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = html.unescape(s)
    return WHITESPACE_RE.sub(" ", s).strip()


def clean_mental_health_text(text: str) -> str:
    """
    Clean mental health text matching Phase 3 training preprocessing:
    removes URLs, HTML tags, and @mentions while preserving negations,
    contractions, pronouns, and ! / ? emphasis.
    """
    s = normalize_text(text)
    if not s:
        return ""

    s = URL_RE.sub(" ", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = s.lower()

    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = NON_TEXT_RE.sub(" ", s)
    s = re.sub(r"(?<![a-z0-9])'|'(?![a-z0-9])", " ", s)
    s = MULTI_PUNCT_RE.sub(r"\1", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def clean_text(text: str) -> str:
    """Clean mental health text using the training-aligned preprocessing function."""
    return clean_mental_health_text(text)


@dataclass
class TransformationConfig:
    preprocessor_path: str
    target_column: str


TRANSFORM_CONFIG = {
    "mental_health": {
        "preprocessor_path": os.path.join("models", "mental_health", "vectorizer.pkl"),
        "target_column": "status",
        "text_column": "statement",
    },
    "stroke": {
        "preprocessor_path": os.path.join("models", "stroke", "preprocessor.pkl"),
        "target_column": "stroke",
        "drop_columns": ["id"],
        "numerical_columns": ["age", "avg_glucose_level", "bmi"],
        "categorical_columns": ["gender", "hypertension", "heart_disease",
                                 "ever_married", "work_type", "Residence_type", "smoking_status"],
    },
    "diabetes": {
        "preprocessor_path": os.path.join("models", "diabetes", "preprocessor.pkl"),
        "target_column": "Outcome",
        "drop_columns": [],
        "numerical_columns": ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                               "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"],
        "categorical_columns": [],
    },
}


class DataTransformation:
    def __init__(self, module_name: str):
        if module_name not in TRANSFORM_CONFIG:
            raise ValueError(f"Unknown module_name '{module_name}'")
        self.module_name = module_name
        self.config = TRANSFORM_CONFIG[module_name]

    # ---------------- Tabular path (stroke, diabetes) ----------------
    def _build_tabular_preprocessor(self):
        num_cols = self.config.get("numerical_columns", [])
        cat_cols = self.config.get("categorical_columns", [])

        num_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        cat_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        transformers = []
        if num_cols:
            transformers.append(("num", num_pipeline, num_cols))
        if cat_cols:
            transformers.append(("cat", cat_pipeline, cat_cols))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    def build_preprocessor(self):
        """Return an unfitted preprocessor so callers can fit inside CV folds."""
        if self.module_name == "mental_health":
            return TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        return self._build_tabular_preprocessor()

    def save_preprocessor(self, preprocessor, file_path: str = None):
        """Persist a fitted preprocessor to file_path or the module's default path."""
        target_path = file_path or self.config["preprocessor_path"]
        save_object(target_path, preprocessor)
        logging.info(f"[{self.module_name}] Preprocessor saved to {target_path}")

    def load_raw_splits(self, train_path: str, test_path: str):
        """Load train/test splits and separate features and targets without fitting."""
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            target_col = self.config["target_column"]

            if self.module_name == "mental_health":
                text_col = self.config["text_column"]
                X_train = train_df[text_col].apply(clean_text)
                X_test = test_df[text_col].apply(clean_text)
                return X_train, train_df[target_col].values, X_test, test_df[target_col].values

            drop_cols = [target_col] + self.config.get("drop_columns", [])
            X_train = train_df.drop(columns=drop_cols, errors="ignore")
            X_test = test_df.drop(columns=drop_cols, errors="ignore")

            expected_cols = (
                self.config.get("numerical_columns", [])
                + self.config.get("categorical_columns", [])
            )
            missing_train = [c for c in expected_cols if c not in X_train.columns]
            missing_test = [c for c in expected_cols if c not in X_test.columns]
            if missing_train or missing_test:
                raise ValueError(
                    f"[{self.module_name}] Missing feature columns. "
                    f"Train missing: {missing_train}, Test missing: {missing_test}"
                )

            X_train = X_train[expected_cols].copy()
            X_test = X_test[expected_cols].copy()
            y_train = train_df[target_col].values
            y_test = test_df[target_col].values
            return X_train, y_train, X_test, y_test
        except Exception as e:
            raise CustomException(e, sys)

    def _transform_tabular(self, train_path, test_path):
        X_train, y_train, X_test, y_test = self.load_raw_splits(train_path, test_path)

        preprocessor = self._build_tabular_preprocessor()
        X_train_arr = preprocessor.fit_transform(X_train)
        X_test_arr = preprocessor.transform(X_test)

        self.save_preprocessor(preprocessor)
        return X_train_arr, y_train, X_test_arr, y_test

    # ---------------- Text path (mental_health) ----------------
    def _transform_text(self, train_path, test_path):
        X_train_text, y_train, X_test_text, y_test = self.load_raw_splits(train_path, test_path)

        vectorizer = self.build_preprocessor()
        X_train_arr = vectorizer.fit_transform(X_train_text)
        X_test_arr = vectorizer.transform(X_test_text)

        self.save_preprocessor(vectorizer)
        logging.info(f"[{self.module_name}] TF-IDF vectorizer saved (vocab size={len(vectorizer.vocabulary_)})")

        return X_train_arr, y_train, X_test_arr, y_test

    # ---------------- Public entrypoint ----------------
    def initiate_data_transformation(self, train_path, test_path):
        try:
            logging.info(f"[{self.module_name}] Starting data transformation")
            if self.module_name == "mental_health":
                return self._transform_text(train_path, test_path)
            else:
                return self._transform_tabular(train_path, test_path)
        except Exception as e:
            raise CustomException(e, sys)
