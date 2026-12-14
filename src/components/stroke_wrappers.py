"""
Stroke wrapper classes  (put this file in  src/components/stroke_wrappers.py)

Kept in a separate module so that the saved best_model.pkl references
`src.components.stroke_wrappers.ThresholdClassifier` instead of `__main__`.
This fixes: NameError: name 'np' is not defined  at prediction time.
"""
import numpy as np


class ProbAverager:
    """Soft-voting: averages predict_proba of several fitted models."""
    def __init__(self, models):
        self.models = models
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class ThresholdClassifier:
    """Fitted model + tuned decision threshold. predict() uses the threshold."""
    def __init__(self, model, threshold):
        self.model = model
        self.threshold = float(threshold)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)