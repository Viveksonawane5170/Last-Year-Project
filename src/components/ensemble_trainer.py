


import os
import sys
import csv
import numpy as np

from sklearn.base import clone
from sklearn.ensemble import (
    VotingClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


class EnsembleTrainer:

    def __init__(self, module_name):

        self.module_name = module_name

        self.config = {

            "diabetes": {
                "model_path": "models/diabetes/best_ensemble_model.pkl",
                "result_path": "results/diabetes/model_evaluation/ensemble_comparison.csv",
                "average": "binary",
            },

            # Stroke ensemble gets a separate model file.
            # This protects the optimized best_model.pkl.
            "stroke": {
                "model_path": "models/stroke/best_ensemble_model.pkl",
                "result_path": "results/stroke/model_evaluation/ensemble_comparison.csv",
                "average": "binary",
            },

            "mental_health": {
                "model_path": "models/mental_health/best_ensemble_model.pkl",
                "result_path": "results/mental_health/model_evaluation/ensemble_comparison.csv",
                "average": "macro",
            }
        }

    # ---------------------------------------------------------
    # CREATE BASE MODELS
    # ---------------------------------------------------------

    def _build_voting_estimators(self, pos_weight: float = 1.0):
        is_stroke = self.module_name == "stroke"
        return [
            (
                "dt",
                DecisionTreeClassifier(
                    max_depth=5,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    class_weight="balanced" if is_stroke else None,
                    random_state=42,
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample" if is_stroke else None,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
            (
                "gb",
                GradientBoostingClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=3,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                ),
            ),
            (
                "xgb",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    min_child_weight=3,
                    gamma=0,
                    scale_pos_weight=pos_weight if is_stroke else 1.0,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]

    def create_base_models(self, pos_weight: float = 1.0):
        name_map = {
            "dt": "Decision Tree",
            "rf": "Random Forest",
            "gb": "Gradient Boosting",
            "xgb": "XGBoost",
        }
        return {
            name_map[key]: est for key, est in self._build_voting_estimators(pos_weight)
        }

    # ---------------------------------------------------------
    # EVALUATE MODEL
    # ---------------------------------------------------------

    def evaluate_model(self, model, X_test, y_test):

        average = self.config[self.module_name]["average"]
        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average=average,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average=average,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average=average,
            zero_division=0
        )

        roc_auc = None

        if average == "binary" and hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(X_test)[:, 1]

            roc_auc = roc_auc_score(
                y_test,
                probabilities
            )

        elif average == "binary" and hasattr(model, "decision_function"):

            scores = model.decision_function(X_test)

            roc_auc = roc_auc_score(
                y_test,
                scores
            )

        cm = confusion_matrix(
            y_test,
            predictions
        )

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc) if roc_auc is not None else None,
            "confusion_matrix": cm.tolist()
        }

    # ---------------------------------------------------------
    # ENSEMBLE TRAINING
    # ---------------------------------------------------------

    def initiate_ensemble_training(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        preprocessor=None,
        X_train_proc=None,
        X_test_proc=None
    ):

        try:

            if self.module_name not in self.config:
                raise ValueError(
                    f"Unknown module: {self.module_name}"
                )

            logging.info(
                f"Starting ensemble training for {self.module_name}"
            )

            if X_train_proc is None:
                X_train_proc = X_train
            if X_test_proc is None:
                X_test_proc = X_test

            if hasattr(X_train_proc, "toarray"):
                X_train_proc = X_train_proc.toarray()

            if hasattr(X_test_proc, "toarray"):
                X_test_proc = X_test_proc.toarray()

            if preprocessor is None and hasattr(X_train, "toarray"):
                X_train = X_train.toarray()

            y_train_arr = np.asarray(y_train)
            pos_weight = float(
                (y_train_arr == 0).sum() / max((y_train_arr == 1).sum(), 1)
            )

            average = self.config[self.module_name]["average"]
            cv_scoring = "f1" if average == "binary" else f"f1_{average}"
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            candidates = self.create_base_models(pos_weight)
            candidates["Hard Voting"] = VotingClassifier(
                estimators=self._build_voting_estimators(pos_weight),
                voting="hard"
            )
            candidates["Soft Voting"] = VotingClassifier(
                estimators=self._build_voting_estimators(pos_weight),
                voting="soft"
            )

            results = {}
            fitted_models = {}

            for name, model in candidates.items():
                print(f"\nTraining {name}...")

                cv_estimator = (
                    Pipeline([("preprocessor", clone(preprocessor)), ("clf", clone(model))])
                    if preprocessor is not None
                    else clone(model)
                )
                cv_f1 = float(np.mean(cross_val_score(
                    cv_estimator, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1
                )))

                fitted = clone(model).fit(X_train_proc, y_train)
                fitted_models[name] = fitted

                metrics = self.evaluate_model(fitted, X_test_proc, y_test)
                metrics["cv_f1"] = cv_f1
                results[name] = metrics

                print(name)
                print(f"CV F1    : {metrics['cv_f1']:.4f}")
                print(f"Accuracy : {metrics['accuracy']:.4f}")
                print(f"Precision: {metrics['precision']:.4f}")
                print(f"Recall   : {metrics['recall']:.4f}")
                print(f"F1 Score : {metrics['f1_score']:.4f}")
                if metrics["roc_auc"] is not None:
                    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

            # Select best model strictly by CV F1 (no test-set leakage)
            best_name = max(
                results,
                key=lambda x: results[x]["cv_f1"]
            )
            best_score = results[best_name]["cv_f1"]
            best_model = fitted_models[best_name]

            # Save final best model
            model_path = self.config[self.module_name]["model_path"]
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            save_object(model_path, best_model)
            print(f"\nFinal model saved at: {model_path}")

            # Save comparison CSV
            result_path = self.config[self.module_name]["result_path"]
            os.makedirs(os.path.dirname(result_path), exist_ok=True)

            with open(result_path, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "model",
                    "cv_f1",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1_score",
                    "roc_auc"
                ])
                for name, metrics in results.items():
                    writer.writerow([
                        name,
                        metrics["cv_f1"],
                        metrics["accuracy"],
                        metrics["precision"],
                        metrics["recall"],
                        metrics["f1_score"],
                        metrics["roc_auc"]
                    ])

            print("\n" + "=" * 60)
            print(f"BEST ENSEMBLE MODEL (CV): {best_name}")
            print(f"BEST CV F1 SCORE: {best_score:.4f}")
            print("=" * 60)

            logging.info(f"Best ensemble model: {best_name}")

            return (
                best_name,
                best_score,
                results
            )

        except Exception as e:

            raise CustomException(
                e,
                sys
            )
