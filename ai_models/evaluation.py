"""Shared evaluation helpers for LectureLab's AI models.

Every metric here is computed from real held-out predictions. Nothing is
hardcoded: if the data or model changes, the numbers change with it.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)


def classification_metrics(y_true, y_pred, labels, y_proba=None,
                           proba_labels=None) -> dict:
    """Accuracy, balanced accuracy, macro P/R/F1, per-class scores, confusion.

    Macro averages give each class equal weight, which matters here because
    the classes are imbalanced (Graduate is much larger than Enrolled).
    Accuracy alone would hide poor performance on the smaller classes.
    Log loss (when probabilities are supplied) also penalises confident
    wrong probabilities, not just wrong labels.
    """
    support = pd.Series(list(y_true)).value_counts()
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0)),
        "precision_per_class": {label: float(value) for label, value in zip(
            labels, precision_score(y_true, y_pred, average=None,
                                    labels=labels, zero_division=0))},
        "recall_per_class": {label: float(value) for label, value in zip(
            labels, recall_score(y_true, y_pred, average=None,
                                 labels=labels, zero_division=0))},
        "f1_per_class": {label: float(value) for label, value in zip(
            labels, f1_score(y_true, y_pred, average=None,
                             labels=labels, zero_division=0))},
        "support_per_class": {label: int(support.get(label, 0))
                              for label in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "labels": list(labels),
    }
    if y_proba is not None and proba_labels is not None:
        # Reorder probability columns into the canonical label order.
        proba = np.asarray(y_proba, dtype=float)
        order = [list(proba_labels).index(label) for label in labels]
        metrics["log_loss"] = float(log_loss(
            y_true, proba[:, order], labels=labels))
    return metrics


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, median AE, RMSE, R2 and bias for a regression model.

    MAE = average absolute error, in the target's own units (grade points
    for G3, exam marks for Exam_Score), so MAE values from models with
    different target scales must not be compared directly.
    R2 = share of variance explained (1.0 is perfect, 0 is no better than
    always predicting the mean). Bias = mean(predicted - actual); a value
    near zero means no systematic over- or under-prediction on average.
    """
    errors = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_absolute_error": float(median_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "bias": float(errors.mean()),
    }


def actual_vs_predicted(y_true, y_pred) -> pd.DataFrame:
    """Table of actual vs predicted values with the error for each test row."""
    frame = pd.DataFrame({"actual": list(y_true), "predicted": list(y_pred)})
    frame["error"] = frame["predicted"] - frame["actual"]
    frame["absolute_error"] = frame["error"].abs()
    return frame


def regression_comparison(results: list[dict]) -> pd.DataFrame:
    """Small comparison table for the two regression models.

    Each result dict needs: model, dataset, target, train_rows, test_rows,
    mae, r2. The targets use different scales (G3 is 0-20, Exam_Score is
    roughly 55-101), so compare R2 across models, and MAE only within a model.
    """
    return pd.DataFrame(results)[[
        "model", "dataset", "target", "train_rows", "test_rows", "mae", "r2",
    ]]


def jsonable_metrics(metrics: dict) -> dict:
    """Convert a metrics dict (numpy arrays/scalars) into JSON-safe values."""
    converted = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            converted[key] = value.tolist()
        elif isinstance(value, dict):
            converted[key] = {str(k): (int(v) if isinstance(
                v, (int, np.integer)) and not isinstance(v, bool)
                else float(v) if isinstance(v, (float, np.floating))
                else v) for k, v in value.items()}
        elif isinstance(value, (np.floating, np.integer)):
            converted[key] = float(value)
        else:
            converted[key] = value
    return converted
