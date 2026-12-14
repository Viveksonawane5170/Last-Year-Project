
import argparse
import os
import sys

from sklearn.base import clone

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.ensemble_trainer import EnsembleTrainer
from src.exception import CustomException
from src.logger import logging


ALL_MODULES = ["diabetes", "stroke", "mental_health"]


def run_ensemble(module_name):

    try:
        logging.info(
            f"Starting ensemble pipeline for {module_name}"
        )

        # STEP 1: DATA INGESTION
        ingestion = DataIngestion(
            module_name=module_name
        )

        train_path, test_path = (
            ingestion.initiate_data_ingestion()
        )

        # STEP 2: LOAD RAW SPLITS & PREPARE UN-FITTED PREPROCESSOR
        transformation = DataTransformation(
            module_name=module_name
        )

        X_train_raw, y_train, X_test_raw, y_test = (
            transformation.load_raw_splits(
                train_path,
                test_path
            )
        )
        base_preprocessor = transformation.build_preprocessor()
        fitted_preprocessor = clone(base_preprocessor)
        X_train_proc = fitted_preprocessor.fit_transform(X_train_raw)
        X_test_proc = fitted_preprocessor.transform(X_test_raw)
        transformation.save_preprocessor(
            fitted_preprocessor,
            file_path=os.path.join("models", module_name, "ensemble_preprocessor.pkl"),
        )

        # STEP 3: ENSEMBLE TRAINING (LEAK-FREE CV)
        trainer = EnsembleTrainer(
            module_name=module_name
        )

        best_name, best_score, results = (
            trainer.initiate_ensemble_training(
                X_train_raw,
                y_train,
                X_test_raw,
                y_test,
                preprocessor=base_preprocessor,
                X_train_proc=X_train_proc,
                X_test_proc=X_test_proc,
            )
        )

        print("\n" + "=" * 60)
        print(f"MODULE: {module_name}")
        print(f"FINAL BEST MODEL (CV): {best_name}")
        print(f"FINAL CV F1 SCORE: {best_score:.4f}")
        print("=" * 60)

        logging.info(
            f"Ensemble pipeline completed for {module_name}"
        )

        return best_name, best_score, results

    except Exception as e:
        logging.error(
            f"Ensemble pipeline failed for {module_name}: {str(e)}"
        )
        raise CustomException(e, sys)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run ensemble training for a project module."
    )

    parser.add_argument(
        "--module",
        type=str,
        default="diabetes",
        choices=ALL_MODULES + ["all"],
        help="Select diabetes, stroke, mental_health or all"
    )

    args = parser.parse_args()

    if args.module == "all":
        for module in ALL_MODULES:
            run_ensemble(module)
    else:
        run_ensemble(args.module)
