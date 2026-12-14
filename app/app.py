"""
Flask app: single entrypoint, one route per module.
Run with: python app/app.py   (from project root)
Then open http://127.0.0.1:5000
"""

import csv
import json
import os
import sys
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, redirect, render_template, request, url_for

from src.pipeline.predict_pipeline import MODEL_PATHS, PredictPipeline

app = Flask(__name__)
pipeline = PredictPipeline()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HISTORY_FILE = os.path.join(PROJECT_ROOT, "logs", "prediction_history.json")
MAX_HISTORY_ITEMS = 100


def _load_history() -> list:
    """Load real prediction history entries from disk (empty list if none)."""
    if not os.path.isfile(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _append_history(entry: dict) -> None:
    """Append a real prediction entry to the JSON history log."""
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    history = _load_history()
    history.insert(0, entry)
    history = history[:MAX_HISTORY_ITEMS]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def _read_best_module_metrics(module_name: str) -> dict:
    """Read real evaluation metrics for the selected model from results/metadata files."""
    if module_name == "mental_health":
        meta_path = os.path.join(PROJECT_ROOT, "models", "mental_health", "model_metadata.json")
        if not os.path.isfile(meta_path):
            return {}
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return {
                "model_name": meta.get("model_name") or meta.get("selected_model_name"),
                "threshold": None,
                "f1": meta.get("test_macro_f1"),
                "macro_f1": meta.get("test_macro_f1"),
                "weighted_f1": meta.get("test_weighted_f1"),
                "cv_macro_f1": meta.get("cv_macro_f1"),
                "roc_auc": None,
                "recall": meta.get("test_macro_recall"),
                "accuracy": meta.get("test_accuracy"),
                "num_classes": len(meta.get("target_classes", [])),
            }
        except Exception:
            return {}

    candidates = [
        os.path.join(PROJECT_ROOT, "results", module_name, "model_evaluation", "optimized_comparison.csv"),
        os.path.join(PROJECT_ROOT, "results", module_name, "optimized_comparison.csv"),
    ]
    csv_path = next((p for p in candidates if os.path.isfile(p)), None)
    if csv_path is None:
        return {}
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return {}
        if module_name == "stroke":
            selected = next(
                (r for r in rows if str(r.get("selected_best", "")).strip().lower() == "true"),
                rows[0],
            )
            return {
                "model_name": selected.get("model"),
                "threshold": float(selected["threshold"]) if selected.get("threshold") else None,
                "f1": float(selected["f1"]) if selected.get("f1") else None,
                "f2": float(selected["f2"]) if selected.get("f2") else None,
                "roc_auc": float(selected["roc_auc"]) if selected.get("roc_auc") else None,
                "recall": float(selected["recall"]) if selected.get("recall") else None,
                "accuracy": float(selected["accuracy"]) if selected.get("accuracy") else None,
            }
        # Diabetes optimized_comparison.csv is sorted descending by SelectionScore
        selected = rows[0]
        return {
            "model_name": selected.get("Model"),
            "threshold": float(selected["Threshold"]) if selected.get("Threshold") else None,
            "f1": float(selected["F1"]) if selected.get("F1") else None,
            "roc_auc": float(selected["ROC_AUC"]) if selected.get("ROC_AUC") else None,
            "recall": float(selected["Recall"]) if selected.get("Recall") else None,
            "accuracy": float(selected["Accuracy"]) if selected.get("Accuracy") else None,
        }
    except Exception:
        return {}


def _get_module_statuses() -> dict:
    """Inspect real artifact existence and metrics for all 3 modules."""
    statuses = {}
    for mod in ("diabetes", "stroke", "mental_health"):
        paths = MODEL_PATHS[mod]
        model_exists = os.path.isfile(paths["model"])
        prep_exists = os.path.isfile(paths["preprocessor"])
        bundled_pipeline = bool(mod == "mental_health" and model_exists and not prep_exists)
        prep_ready = prep_exists or bundled_pipeline
        metrics = _read_best_module_metrics(mod)
        if model_exists and prep_ready:
            state = "active"
            label = "Active"
        else:
            state = "pending"
            label = "Not Trained"
        statuses[mod] = {
            "state": state,
            "status_label": label,
            "model_exists": model_exists,
            "preprocessor_exists": prep_ready,
            "bundled_pipeline": bundled_pipeline,
            "metrics": metrics,
        }
    return statuses


def _build_activity_series(history: list) -> list:
    """Aggregate real prediction counts per date and module (only real records)."""
    if not history:
        return []
    buckets = {}
    for item in reversed(history):
        day = str(item.get("timestamp", ""))[:10] or "Unknown"
        if day not in buckets:
            buckets[day] = {"date": day, "diabetes": 0, "stroke": 0, "mental_health": 0, "total": 0}
        mod = item.get("module_key")
        if mod in ("diabetes", "stroke", "mental_health"):
            buckets[day][mod] += 1
        buckets[day]["total"] += 1
    return list(buckets.values())[-7:]


@app.context_processor
def inject_layout_context():
    statuses = _get_module_statuses()
    history = _load_history()
    active_count = sum(1 for item in statuses.values() if item["state"] == "active")
    return {
        "nav_statuses": statuses,
        "total_predictions_count": len(history),
        "active_modules_count": active_count,
    }


def _parse_int(form_data: dict, field: str, label: str) -> int:
    raw = (form_data.get(field) or "").strip()
    if raw == "":
        raise ValueError(f"{label} is required.")
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{label} must be a whole number.") from exc
    if int(val) != val:
        raise ValueError(f"{label} must be a whole number.")
    return int(val)


def _parse_float(form_data: dict, field: str, label: str, allow_empty: bool = False):
    raw = (form_data.get(field) or "").strip()
    if raw == "":
        if allow_empty:
            return None
        raise ValueError(f"{label} is required.")
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid number.") from exc


def _format_prediction_error(module_name: str, exc: Exception) -> str:
    cause = getattr(exc, "__cause__", None) or exc
    if isinstance(cause, ValueError):
        return f"Invalid input: {cause}"
    if isinstance(cause, (FileNotFoundError, RuntimeError)):
        return f"Model not ready for {module_name}. ({cause})"
    return f"Prediction failed for {module_name}. ({exc})"


@app.route("/")
def home():
    statuses = _get_module_statuses()
    history = _load_history()
    activity_series = _build_activity_series(history)
    return render_template(
        "index.html",
        statuses=statuses,
        recent_history=history[:8],
        total_predictions=len(history),
        activity_series=activity_series,
    )


# ---------------- Mental Health ----------------
@app.route("/mental-health", methods=["GET", "POST"])
def mental_health():
    result = None
    error = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            text_value = (form_data.get("text") or "").strip()
            if not text_value:
                raise ValueError("Please enter text describing mood, thoughts, or symptoms.")

            raw_result = pipeline.predict_mental_health(text_value)
            prediction_label = str(raw_result.get("prediction") or "").strip()
            if not prediction_label:
                raise RuntimeError("Mental Health model returned an empty prediction.")

            is_high_risk = prediction_label.lower() != "normal"
            confidence = raw_result.get("confidence")
            result = {
                "prediction": prediction_label,
                "label": prediction_label,
                "is_high_risk": is_high_risk,
                "confidence": confidence,
                "disclaimer": "Research-based text classification result, not a clinical diagnosis.",
            }
            preview = text_value[:60] + ("..." if len(text_value) > 60 else "")
            word_total = len(text_value.split())
            _append_history({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "module": "Mental Health",
                "module_key": "mental_health",
                "label": prediction_label,
                "is_high_risk": is_high_risk,
                "probability": None,
                "confidence": confidence,
                "threshold": None,
                "summary": f'Text ({word_total} words): "{preview}"',
            })
        except Exception as e:
            error = _format_prediction_error("mental_health", e)

    return render_template("mental_health.html", result=result, error=error, form_data=form_data)


# ---------------- Stroke ----------------
@app.route("/stroke", methods=["GET", "POST"])
def stroke():
    result = None
    error = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            input_dict = {
                "gender": form_data.get("gender"),
                "age": _parse_float(form_data, "age", "Age"),
                "hypertension": _parse_int(form_data, "hypertension", "Hypertension"),
                "heart_disease": _parse_int(form_data, "heart_disease", "Heart Disease"),
                "ever_married": form_data.get("ever_married"),
                "work_type": form_data.get("work_type"),
                "Residence_type": form_data.get("residence_type"),
                "avg_glucose_level": _parse_float(form_data, "avg_glucose_level", "Avg Glucose Level"),
                "bmi": _parse_float(form_data, "bmi", "BMI", allow_empty=True),
                "smoking_status": form_data.get("smoking_status"),
            }
            raw_result = pipeline.predict_stroke(input_dict)
            is_high_risk = raw_result["prediction"] == 1
            label = "High Risk of Stroke" if is_high_risk else "Low Risk of Stroke"
            result = {
                "prediction": raw_result["prediction"],
                "label": label,
                "is_high_risk": is_high_risk,
                "confidence": raw_result.get("confidence"),
                "probability": raw_result.get("probability"),
                "threshold": raw_result.get("threshold"),
                "model_name": raw_result.get("model_name"),
            }
            _append_history({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "module": "Brain Stroke",
                "module_key": "stroke",
                "label": label,
                "is_high_risk": is_high_risk,
                "probability": raw_result.get("probability"),
                "confidence": raw_result.get("confidence"),
                "threshold": raw_result.get("threshold"),
                "model_name": raw_result.get("model_name"),
                "summary": (
                    f"Age {input_dict['age']:.0f}, Glucose {input_dict['avg_glucose_level']:.1f}"
                ),
            })
        except Exception as e:
            error = _format_prediction_error("stroke", e)

    return render_template("stroke.html", result=result, error=error, form_data=form_data)


# ---------------- Diabetes ----------------
@app.route("/diabetes", methods=["GET", "POST"])
def diabetes():
    result = None
    error = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            input_dict = {
                "Pregnancies": _parse_int(form_data, "pregnancies", "Pregnancies"),
                "Glucose": _parse_float(form_data, "glucose", "Glucose"),
                "BloodPressure": _parse_float(form_data, "blood_pressure", "Blood Pressure"),
                "SkinThickness": _parse_float(form_data, "skin_thickness", "Skin Thickness", allow_empty=True),
                "Insulin": _parse_float(form_data, "insulin", "Insulin", allow_empty=True),
                "BMI": _parse_float(form_data, "bmi", "BMI"),
                "DiabetesPedigreeFunction": _parse_float(form_data, "dpf", "Diabetes Pedigree Function"),
                "Age": _parse_int(form_data, "age", "Age"),
            }
            raw_result = pipeline.predict_diabetes(input_dict)
            is_high_risk = raw_result["prediction"] == 1
            label = "Diabetic (High Risk)" if is_high_risk else "Not Diabetic (Low Risk)"
            result = {
                "prediction": raw_result["prediction"],
                "label": label,
                "is_high_risk": is_high_risk,
                "confidence": raw_result.get("confidence"),
                "probability": raw_result.get("probability"),
                "threshold": raw_result.get("threshold"),
                "model_name": raw_result.get("model_name"),
            }
            _append_history({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "module": "Diabetes",
                "module_key": "diabetes",
                "label": label,
                "is_high_risk": is_high_risk,
                "probability": raw_result.get("probability"),
                "confidence": raw_result.get("confidence"),
                "threshold": raw_result.get("threshold"),
                "model_name": raw_result.get("model_name"),
                "summary": (
                    f"Age {input_dict['Age']}, Glucose {input_dict['Glucose']:.0f}, BMI {input_dict['BMI']:.1f}"
                ),
            })
        except Exception as e:
            error = _format_prediction_error("diabetes", e)

    return render_template("diabetes.html", result=result, error=error, form_data=form_data)


# ---------------- History / About / Settings / Logout ----------------
@app.route("/history")
def history():
    entries = _load_history()
    activity_series = _build_activity_series(entries)
    return render_template(
        "history.html",
        history=entries,
        activity_series=activity_series,
    )


@app.route("/history/clear", methods=["POST"])
def clear_history():
    if os.path.isfile(HISTORY_FILE):
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)
    return redirect(url_for("history"))


@app.route("/about")
def about():
    statuses = _get_module_statuses()
    return render_template("about.html", statuses=statuses)


@app.route("/settings")
def settings():
    statuses = _get_module_statuses()
    return render_template("settings.html", statuses=statuses, model_paths=MODEL_PATHS)


@app.route("/logout")
def logout():
    return redirect(url_for("home", logged_out="1"))


if __name__ == "__main__":
    app.run(debug=True)
