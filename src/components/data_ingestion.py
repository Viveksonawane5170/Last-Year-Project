
"""
Data Ingestion Component

Handles datasets for:
1. Mental Health
2. Stroke
3. Diabetes

Creates train/test splits and reuses existing splits
unless force_recreate=True.
"""

import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


MODULE_CONFIG = {
    "mental_health": {
        "raw_data_path": os.path.join(
            "data", "raw", "mental_health", "mental_health_data.csv.csv"
        ),
        "train_path": os.path.join(
            "data", "processed", "mental_health", "train.csv"
        ),
        "test_path": os.path.join(
            "data", "processed", "mental_health", "test.csv"
        ),
        "target_column": "status",
    },

    "stroke": {
        "raw_data_path": os.path.join(
            "data", "raw", "stroke", "stroke_raw.csv"
        ),
        "train_path": os.path.join(
            "data", "processed", "stroke", "train.csv"
        ),
        "test_path": os.path.join(
            "data", "processed", "stroke", "test.csv"
        ),
        "target_column": "stroke",
    },

    "diabetes": {
        "raw_data_path": os.path.join(
            "data", "raw", "diabetes", "diabetes_clean.csv"
        ),
        "train_path": os.path.join(
            "data", "processed", "diabetes", "train.csv"
        ),
        "test_path": os.path.join(
            "data", "processed", "diabetes", "test.csv"
        ),
        "target_column": "Outcome",
    },
}


@dataclass
class DataIngestionConfig:
    raw_data_path: str
    train_path: str
    test_path: str
    target_column: str


class DataIngestion:

    def __init__(self, module_name: str):

        if module_name not in MODULE_CONFIG:
            raise ValueError(
                f"Unknown module: {module_name}. "
                f"Available modules: {list(MODULE_CONFIG)}"
            )

        self.module_name = module_name

        self.config = DataIngestionConfig(
            **MODULE_CONFIG[module_name]
        )

    def _validate_dataset(self, df):

        if df.empty:
            raise ValueError(
                f"[{self.module_name}] Dataset is empty."
            )

        target = self.config.target_column

        if target not in df.columns:
            raise ValueError(
                f"[{self.module_name}] Target column "
                f"'{target}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        if df[target].isna().any():
            raise ValueError(
                f"[{self.module_name}] Target column contains "
                f"missing values."
            )

        if df[target].nunique() < 2:
            raise ValueError(
                f"[{self.module_name}] Target must contain "
                f"at least two classes."
            )

        class_counts = df[target].value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                f"[{self.module_name}] Every target class must "
                f"have at least two samples for stratified splitting."
            )

    def _existing_split_available(self):

        return (
            os.path.isfile(self.config.train_path)
            and os.path.isfile(self.config.test_path)
        )

    def initiate_data_ingestion(
        self,
        test_size=0.2,
        random_state=42,
        force_recreate=False
    ):

        try:

            logging.info(
                f"[{self.module_name}] Data ingestion started."
            )

            # ------------------------------------------------
            # 1. Reuse existing split when available
            # ------------------------------------------------

            if (
                not force_recreate
                and self._existing_split_available()
            ):

                logging.info(
                    f"[{self.module_name}] Reusing existing "
                    f"train/test split."
                )

                return (
                    self.config.train_path,
                    self.config.test_path
                )

            # ------------------------------------------------
            # 2. Validate test size
            # ------------------------------------------------

            if not 0 < test_size < 1:
                raise ValueError(
                    "test_size must be between 0 and 1."
                )

            # ------------------------------------------------
            # 3. Check raw dataset
            # ------------------------------------------------

            if not os.path.isfile(
                self.config.raw_data_path
            ):
                raise FileNotFoundError(
                    f"Dataset not found: "
                    f"{self.config.raw_data_path}"
                )

            df = pd.read_csv(
                self.config.raw_data_path
            )

            logging.info(
                f"[{self.module_name}] Dataset shape: {df.shape}"
            )

            self._validate_dataset(df)

            # ------------------------------------------------
            # 4. Create stratified split
            # ------------------------------------------------

            train_set, test_set = train_test_split(
                df,
                test_size=test_size,
                random_state=random_state,
                stratify=df[self.config.target_column]
            )

            # ------------------------------------------------
            # 5. Create output directories
            # ------------------------------------------------

            os.makedirs(
                os.path.dirname(self.config.train_path),
                exist_ok=True
            )

            os.makedirs(
                os.path.dirname(self.config.test_path),
                exist_ok=True
            )

            # ------------------------------------------------
            # 6. Save both splits
            # ------------------------------------------------

            train_set.to_csv(
                self.config.train_path,
                index=False
            )

            test_set.to_csv(
                self.config.test_path,
                index=False
            )

            logging.info(
                f"[{self.module_name}] Split created successfully. "
                f"Train: {train_set.shape}, "
                f"Test: {test_set.shape}"
            )

            return (
                self.config.train_path,
                self.config.test_path
            )

        except Exception as e:

            logging.error(
                f"[{self.module_name}] Data ingestion failed: {str(e)}"
            )

            raise CustomException(e, sys)


if __name__ == "__main__":

    ingestion = DataIngestion("diabetes")

    train_path, test_path = (
        ingestion.initiate_data_ingestion()
    )

    print("Train:", train_path)
    print("Test:", test_path)
