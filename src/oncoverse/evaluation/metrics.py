from __future__ import annotations

from numbers import Integral
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_curve,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.multiclass import unique_labels
from scipy.stats import rankdata

from ..core.exceptions import DataValidationError
from ..random_seeds import validate_random_seed


__all__ = [
    "compute_classification_metrics",
    "compute_regression_metrics",
    "compute_metrics",
    "optimize_binary_threshold",
    "bootstrap_confidence_interval",
    "roc_curve_points",
    "precision_recall_curve_points",
    "confusion_matrix_data",
]


def _as_vector(values: Any, *, name: str) -> np.ndarray:
    """Return a non-empty one-dimensional array without silently dropping NaNs."""
    if values is None:
        raise DataValidationError(f"{name} must not be None")
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must be a regular one-dimensional array") from exc
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1:
        raise DataValidationError(f"{name} must be one-dimensional (or a single-column array)")
    if array.size == 0:
        raise DataValidationError(f"{name} must not be empty")
    try:
        missing = np.asarray(pd.isna(array))
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} contains values that cannot be checked for missingness") from exc
    if missing.any():
        raise DataValidationError(f"{name} must not contain NaN, None, or pandas missing values")
    if np.issubdtype(array.dtype, np.number) and np.isinf(array).any():
        raise DataValidationError(f"{name} must not contain infinite values")
    return array


def _aligned_vectors(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    truth = _as_vector(y_true, name="y_true")
    predictions = _as_vector(y_pred, name="y_pred")
    if len(truth) != len(predictions):
        raise DataValidationError("y_true and y_pred must contain the same number of samples")
    return truth, predictions


def _numeric_vector(values: Any, *, name: str) -> np.ndarray:
    array = _as_vector(values, name=name)
    try:
        numeric = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must contain real numeric values") from exc
    if not np.isfinite(numeric).all():
        raise DataValidationError(f"{name} must contain only finite values")
    return numeric


def _validate_average(average: str) -> str:
    allowed = {"binary", "micro", "macro", "weighted"}
    if average not in allowed:
        raise DataValidationError("average must be one of binary, micro, macro, or weighted")
    return str(average)


def _validate_confidence(confidence: float) -> float:
    try:
        level = float(confidence)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("confidence must be a number strictly between 0 and 1") from exc
    if not np.isfinite(level) or not 0.0 < level < 1.0:
        raise DataValidationError("confidence must be strictly between 0 and 1")
    return level


def _validate_bootstrap_count(n_bootstrap: int, *, allow_zero: bool = False) -> int:
    if isinstance(n_bootstrap, (bool, np.bool_)) or not isinstance(n_bootstrap, Integral):
        raise DataValidationError("n_bootstrap must be a non-negative integer")
    count = int(n_bootstrap)
    minimum = 0 if allow_zero else 1
    if count < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise DataValidationError(f"n_bootstrap must be a {qualifier} integer")
    return count


def _ordered_labels(y_true: np.ndarray, y_pred: np.ndarray | None = None) -> np.ndarray:
    try:
        if y_pred is None:
            return unique_labels(y_true)
        return unique_labels(y_true, y_pred)
    except (TypeError, ValueError):
        # Python cannot order arbitrary mixed label types. Preserve a deterministic
        # order without coercing the labels themselves.
        source = list(y_true) + ([] if y_pred is None else list(y_pred))
        unique: list[Any] = []
        for label in source:
            if label not in unique:
                unique.append(label)
        return np.asarray(sorted(unique, key=lambda value: (type(value).__name__, str(value))), dtype=object)


def _python_label(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _inspect_probability_array(values: Any, n_samples: int, *, name: str) -> tuple[np.ndarray | None, str | None]:
    if values is None:
        return None, None
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return None, f"{name} must contain real numeric probabilities"
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        return None, f"{name} must be one- or two-dimensional"
    if array.shape[0] != n_samples:
        return None, f"{name} must contain one row per sample"
    if array.shape[1] == 0:
        return None, f"{name} must contain at least one column"
    if not np.isfinite(array).all():
        return None, f"{name} contains NaN or infinite values"
    if np.any(array < 0.0) or np.any(array > 1.0):
        return None, f"{name} contains values outside [0, 1]"
    return array, None


def _inspect_score_array(values: Any, n_samples: int, *, name: str = "y_score") -> tuple[np.ndarray | None, str | None]:
    if values is None:
        return None, None
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return None, f"{name} must contain real numeric scores"
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 2 and array.ndim != 1:
        return None, f"{name} must be one- or two-dimensional"
    if array.shape[0] != n_samples:
        return None, f"{name} must contain one row per sample"
    if array.size == 0 or not np.isfinite(array).all():
        return None, f"{name} contains no values or non-finite scores"
    return array, None


def _binary_probability_inputs(
    y_true: np.ndarray,
    y_prob: Any,
    labels: np.ndarray,
) -> tuple[np.ndarray | None, Any, str | None]:
    if len(labels) != 2:
        return None, labels[1] if len(labels) > 1 else None, "binary probability metrics require exactly two classes"
    probabilities, error = _inspect_probability_array(y_prob, len(y_true), name="y_prob")
    if error:
        return None, labels[1], error
    if probabilities is None:
        return None, labels[1], None
    if probabilities.shape[1] == 1:
        positive = probabilities[:, 0]
    elif probabilities.shape[1] == 2:
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
            return None, labels[1], "two-column y_prob rows must sum to one"
        positive = probabilities[:, 1]
    else:
        return None, labels[1], "binary y_prob must have one or two columns"
    return positive, labels[1], None


def _multiclass_probability_inputs(
    y_true: np.ndarray,
    y_prob: Any,
    labels: np.ndarray,
) -> tuple[np.ndarray | None, str | None]:
    if len(labels) <= 2:
        return None, "multiclass probability metrics require more than two classes"
    probabilities, error = _inspect_probability_array(y_prob, len(y_true), name="y_prob")
    if error:
        return None, error
    if probabilities is None:
        return None, "multiclass AUC and probability metrics require y_prob"
    if probabilities.shape[1] != len(labels):
        return None, "multiclass y_prob must have one column for every observed class"
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
        return None, "multiclass y_prob rows must sum to one"
    return probabilities, None


def _binary_scores_for_auc(y_score: Any, n_samples: int) -> tuple[np.ndarray | None, str | None]:
    scores, error = _inspect_score_array(y_score, n_samples)
    if error:
        return None, error
    if scores.ndim == 2 and scores.shape[1] == 1:
        scores = scores[:, 0]
    elif scores.ndim == 2:
        if scores.shape[1] != 2:
            return None, "binary y_score must be one-dimensional, a single column, or two columns"
        scores = scores[:, 1]
    return scores, None


def _binary_auc_from_scores(truth_binary: np.ndarray, scores: np.ndarray) -> float:
    positive_count = int(np.count_nonzero(truth_binary))
    negative_count = int(len(truth_binary) - positive_count)
    if positive_count == 0 or negative_count == 0:
        raise ValueError("AUC is undefined when only one class is present")
    ranks = rankdata(scores, method="average")
    positive_rank_sum = float(np.sum(ranks[truth_binary == 1]))
    return float(
        (positive_rank_sum - positive_count * (positive_count + 1) / 2.0)
        / (positive_count * negative_count)
    )


def _average_precision_from_scores(truth_binary: np.ndarray, scores: np.ndarray) -> float:
    positive_count = int(np.count_nonzero(truth_binary))
    if positive_count == 0:
        raise ValueError("Average precision is undefined when no positive samples are present")
    order = np.argsort(-scores, kind="mergesort")
    sorted_truth = np.asarray(truth_binary, dtype=int)[order]
    sorted_scores = scores[order]
    threshold_ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    true_positives = np.cumsum(sorted_truth)[threshold_ends]
    false_positives = threshold_ends + 1 - true_positives
    precision = true_positives / (true_positives + false_positives)
    positive_increments = np.diff(np.r_[0, true_positives])
    return float(np.sum(positive_increments * precision) / positive_count)


def _binary_log_loss(truth_binary: np.ndarray, probabilities: np.ndarray) -> float:
    epsilon = np.finfo(np.float64).eps
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return float(-np.mean(truth_binary * np.log(clipped) + (1 - truth_binary) * np.log1p(-clipped)))


def _label_indices(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    lookup = {label: index for index, label in enumerate(labels)}
    try:
        return np.fromiter((lookup[value] for value in values), dtype=int, count=len(values))
    except KeyError as exc:
        raise ValueError(f"Target class {exc.args[0]!r} is absent from the probability class labels") from exc


def _probability_metrics(
    y_true: np.ndarray,
    labels: np.ndarray,
    *,
    y_prob: Any = None,
    y_score: Any = None,
    average: str = "macro",
) -> tuple[dict[str, float | None], list[str]]:
    result: dict[str, float | None] = {"log_loss": None, "brier": None, "roc_auc": None, "pr_auc": None}
    notices: list[str] = []
    binary = len(labels) == 2
    if binary:
        positive_probability, positive_label, probability_error = _binary_probability_inputs(y_true, y_prob, labels)
        if probability_error and y_prob is not None:
            notices.append(probability_error)
        if positive_probability is not None and positive_label is not None:
            truth_binary = (y_true == positive_label).astype(int)
            try:
                result["log_loss"] = _binary_log_loss(truth_binary, positive_probability)
                result["brier"] = float(np.mean((truth_binary - positive_probability) ** 2))
                if np.unique(truth_binary).size == 2:
                    result["roc_auc"] = _binary_auc_from_scores(truth_binary, positive_probability)
                    result["pr_auc"] = _average_precision_from_scores(truth_binary, positive_probability)
                else:
                    notices.append("ROC AUC and PR AUC are undefined because the binary target contains only one class")
            except (ValueError, UndefinedMetricWarning) as exc:
                notices.append(f"Binary probability metrics are unavailable: {exc}")
        if result["roc_auc"] is None and y_score is not None:
            scores, score_error = _binary_scores_for_auc(y_score, len(y_true))
            if score_error:
                notices.append(score_error)
            elif len(np.unique(y_true)) == 2:
                truth_binary = (y_true == positive_label).astype(int)
                try:
                    result["roc_auc"] = _binary_auc_from_scores(truth_binary, scores)
                    result["pr_auc"] = _average_precision_from_scores(truth_binary, scores)
                except ValueError as exc:
                    notices.append(f"Score-based ROC AUC and PR AUC are unavailable: {exc}")
            else:
                notices.append("Score-based ROC AUC and PR AUC are undefined because the binary target contains only one class")
        if result["roc_auc"] is None and not notices:
            notices.append("ROC AUC and PR AUC require y_prob or y_score")
        return result, notices

    if len(labels) > 2:
        probabilities, probability_error = _multiclass_probability_inputs(y_true, y_prob, labels)
        if probability_error:
            notices.append(probability_error)
            if y_score is not None:
                notices.append("Multiclass ROC AUC requires multiclass probabilities; raw y_score is not substituted")
            return result, notices
        if np.unique(y_true).size != len(labels):
            notices.append("Multiclass AUC is undefined because at least one class is absent from y_true")
            return result, notices
        try:
            target_indices = _label_indices(y_true, labels)
            epsilon = np.finfo(np.float64).eps
            result["log_loss"] = float(
                -np.mean(np.log(np.clip(probabilities[np.arange(len(y_true)), target_indices], epsilon, 1.0)))
            )
            one_hot = label_binarize(y_true, classes=labels)
            result["brier"] = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
            class_aucs = np.asarray([
                _binary_auc_from_scores(one_hot[:, index], probabilities[:, index])
                for index in range(len(labels))
            ])
            class_aps = np.asarray([
                _average_precision_from_scores(one_hot[:, index], probabilities[:, index])
                for index in range(len(labels))
            ])
            supports = one_hot.sum(axis=0).astype(float)
            if average == "micro":
                result["roc_auc"] = _binary_auc_from_scores(one_hot.ravel(), probabilities.ravel())
                result["pr_auc"] = _average_precision_from_scores(one_hot.ravel(), probabilities.ravel())
            else:
                auc_average = "weighted" if average == "weighted" else "macro"
                pr_average = average if average in {"micro", "macro", "weighted"} else "macro"
                result["roc_auc"] = float(np.average(class_aucs, weights=supports) if auc_average == "weighted" else np.mean(class_aucs))
                result["pr_auc"] = float(np.average(class_aps, weights=supports) if pr_average == "weighted" else np.mean(class_aps))
        except (ValueError, UndefinedMetricWarning) as exc:
            notices.append(f"Multiclass probability metrics are unavailable: {exc}")
    elif y_prob is not None or y_score is not None:
        notices.append("Probability and AUC metrics are undefined because the target contains only one class")
    else:
        notices.append("ROC AUC and PR AUC require y_prob or y_score and at least two classes")
    return result, notices


def _macro_specificity(matrix: np.ndarray) -> float | None:
    total = float(matrix.sum())
    if total == 0:
        return None
    true_positive = np.diag(matrix).astype(float)
    actual_positive = matrix.sum(axis=1).astype(float)
    predicted_positive = matrix.sum(axis=0).astype(float)
    true_negative = total - actual_positive - predicted_positive + true_positive
    actual_negative = total - actual_positive
    values = np.divide(
        true_negative,
        actual_negative,
        out=np.full(len(matrix), np.nan, dtype=float),
        where=actual_negative > 0,
    )
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else None


def _classification_core(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    labels: np.ndarray,
    average: str,
    positive_label: Any,
) -> dict[str, float | None]:
    matrix = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    sample_count = float(matrix.sum())
    true_positive = np.diag(matrix)
    actual_positive = matrix.sum(axis=1)
    predicted_positive = matrix.sum(axis=0)
    false_positive = predicted_positive - true_positive
    false_negative = actual_positive - true_positive
    precision_by_class = np.divide(
        true_positive,
        predicted_positive,
        out=np.zeros(len(labels), dtype=float),
        where=predicted_positive > 0,
    )
    recall_by_class = np.divide(
        true_positive,
        actual_positive,
        out=np.zeros(len(labels), dtype=float),
        where=actual_positive > 0,
    )
    f1_by_class = np.divide(
        2.0 * true_positive,
        2.0 * true_positive + false_positive + false_negative,
        out=np.zeros(len(labels), dtype=float),
        where=(2.0 * true_positive + false_positive + false_negative) > 0,
    )
    accuracy = float(np.trace(matrix) / sample_count)
    if average == "micro":
        precision = recall = f1 = accuracy
    elif average == "weighted":
        precision = float(np.dot(precision_by_class, actual_positive) / sample_count)
        recall = float(np.dot(recall_by_class, actual_positive) / sample_count)
        f1 = float(np.dot(f1_by_class, actual_positive) / sample_count)
    elif average == "binary":
        positive_index = 1 if len(labels) > 1 else 0
        precision = float(precision_by_class[positive_index])
        recall = float(recall_by_class[positive_index])
        f1 = float(f1_by_class[positive_index])
    else:
        precision = float(np.mean(precision_by_class))
        recall = float(np.mean(recall_by_class))
        f1 = float(np.mean(f1_by_class))
    observed_classes = actual_positive > 0
    balanced = float(np.mean(recall_by_class[observed_classes])) if observed_classes.any() else accuracy
    numerator = sample_count * float(np.trace(matrix)) - float(np.dot(actual_positive, predicted_positive))
    denominator_squared = (
        (sample_count**2 - float(np.dot(predicted_positive, predicted_positive)))
        * (sample_count**2 - float(np.dot(actual_positive, actual_positive)))
    )
    mcc = float(numerator / np.sqrt(denominator_squared)) if denominator_squared > 0 else 0.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "sensitivity": recall,
        "specificity": _macro_specificity(matrix),
        "mcc": mcc,
    }


def _per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        for label in labels:
            true_binary = (y_true == label).astype(int)
            pred_binary = (y_pred == label).astype(int)
            precision, recall, f1, support = precision_recall_fscore_support(
                true_binary, pred_binary, labels=[0, 1], average=None, zero_division=0
            )
            matrix = confusion_matrix(true_binary, pred_binary, labels=[0, 1])
            output[str(_python_label(label))] = {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1": float(f1[1]),
                "sensitivity": float(recall[1]),
                "specificity": _macro_specificity(matrix),
                "support": int(support[1]),
            }
    return output


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_prob: Any = None,
    y_score: Any = None,
    *,
    average: str = "macro",
    threshold: float = 0.5,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute classification metrics with honest handling of undefined values.

    Binary one-column probabilities are interpreted as probabilities of the
    lexicographically/order-sorted positive class (the second class). Two-column
    probabilities use that same class order. Multiclass AUC is computed only
    from a complete probability matrix; raw multiclass scores are never treated
    as probabilities.
    """
    truth, predictions = _aligned_vectors(y_true, y_pred)
    average = _validate_average(average)
    level = _validate_confidence(confidence)
    bootstrap_count = _validate_bootstrap_count(n_bootstrap, allow_zero=True)
    seed = validate_random_seed(seed)
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("threshold must be a finite number between 0 and 1") from exc
    if not np.isfinite(threshold_value) or not 0.0 <= threshold_value <= 1.0:
        raise DataValidationError("threshold must be between 0 and 1")

    labels = _ordered_labels(truth, predictions)
    positive_label = labels[1] if len(labels) > 1 else None
    if average == "binary" and len(labels) > 2:
        raise DataValidationError("average='binary' is only valid for binary classification")
    matrix = confusion_matrix(truth, predictions, labels=labels)
    core = _classification_core(
        truth,
        predictions,
        labels=labels,
        average=average,
        positive_label=positive_label,
    )
    probability_metrics, notices = _probability_metrics(
        truth, labels, y_prob=y_prob, y_score=y_score, average=average
    )
    result: dict[str, Any] = {
        **core,
        **probability_metrics,
        "confusion_matrix": matrix.tolist(),
        "labels": [_python_label(label) for label in labels],
        "per_class": _per_class_metrics(truth, predictions, labels),
        "average": average,
        "threshold": threshold_value,
        "confidence_intervals": {},
        "warnings": notices,
    }

    if bootstrap_count > 0 and len(truth) > 1:
        def metric_on_indices(indices: np.ndarray) -> dict[str, float | None]:
            sampled_truth = truth[indices]
            sampled_predictions = predictions[indices]
            sampled_core = _classification_core(
                sampled_truth,
                sampled_predictions,
                labels=labels,
                average=average,
                positive_label=positive_label,
            )
            sampled_probability = _probability_metrics(
                sampled_truth,
                labels,
                y_prob=None if y_prob is None else np.asarray(y_prob)[indices],
                y_score=None if y_score is None else np.asarray(y_score)[indices],
                average=average,
            )[0]
            return {**sampled_core, **sampled_probability}

        interval_data = bootstrap_confidence_interval(
            metric_on_indices,
            data=np.arange(len(truth)),
            confidence=level,
            n_bootstrap=bootstrap_count,
            seed=seed,
            callable_uses_indices=True,
        )
        result["confidence_intervals"] = {
            name: {"mean": values["mean"], "lower": values["lower"], "upper": values["upper"]}
            for name, values in interval_data["metric_intervals"].items()
            if result.get(name) is not None and values["lower"] is not None and values["upper"] is not None
        }
        result["warnings"].extend(interval_data["warnings"])
    elif bootstrap_count == 0:
        result["warnings"].append("Bootstrap confidence intervals were disabled with n_bootstrap=0")
    else:
        result["warnings"].append("Bootstrap confidence intervals require at least two samples")
    return result


def optimize_binary_threshold(
    y_true: Any,
    y_prob: Any,
    *,
    metric: str = "f1",
    thresholds: Any | None = None,
    n_thresholds: int = 201,
) -> dict[str, Any]:
    """Select a binary threshold on validation scores, then evaluate independently on test data."""
    allowed_metrics = {"accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity", "mcc"}
    if metric not in allowed_metrics:
        raise DataValidationError(f"metric must be one of {', '.join(sorted(allowed_metrics))}")
    truth = _as_vector(y_true, name="y_true")
    labels = _ordered_labels(truth)
    if len(labels) != 2:
        raise DataValidationError("Threshold optimization requires exactly two observed classes")
    probabilities, error = _inspect_probability_array(y_prob, len(truth), name="y_prob")
    if error:
        raise DataValidationError(error)
    if probabilities is None or probabilities.shape[1] not in {1, 2}:
        raise DataValidationError("Binary threshold optimization requires one or two probability columns")
    if probabilities.shape[1] == 2 and not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
        raise DataValidationError("Two-column y_prob rows must sum to one")
    positive_probability = probabilities[:, 0] if probabilities.shape[1] == 1 else probabilities[:, 1]

    if thresholds is None:
        if isinstance(n_thresholds, (bool, np.bool_)) or not isinstance(n_thresholds, Integral) or n_thresholds < 2:
            raise DataValidationError("n_thresholds must be an integer of at least 2")
        unique_probabilities = np.unique(positive_probability)
        if unique_probabilities.size <= n_thresholds:
            candidates = np.unique(np.concatenate(([0.0, 1.0], unique_probabilities)))
        else:
            grid = np.linspace(0.0, 1.0, int(n_thresholds))
            candidates = np.unique(np.concatenate((grid, np.quantile(positive_probability, grid))))
    else:
        try:
            candidates = np.unique(np.asarray(thresholds, dtype=np.float64))
        except (TypeError, ValueError) as exc:
            raise DataValidationError("thresholds must contain finite numbers between 0 and 1") from exc
        if candidates.ndim != 1 or candidates.size == 0:
            raise DataValidationError("thresholds must be a non-empty one-dimensional sequence")
        if not np.isfinite(candidates).all() or np.any(candidates < 0.0) or np.any(candidates > 1.0):
            raise DataValidationError("thresholds must contain finite numbers between 0 and 1")

    curve: list[dict[str, float]] = []
    for candidate in candidates:
        predictions = (positive_probability >= candidate).astype(int)
        core = _classification_core(
            truth, predictions, labels=labels, average="binary", positive_label=labels[1]
        )
        value = core[metric]
        curve.append({"threshold": float(candidate), "score": float(value) if value is not None else float("nan")})
    best_score = max(row["score"] for row in curve if np.isfinite(row["score"]))
    tied = [row["threshold"] for row in curve if np.isfinite(row["score"]) and np.isclose(row["score"], best_score)]
    best_threshold = min(tied, key=lambda value: (abs(value - 0.5), value))
    notices = ["Select the threshold on validation data and report performance on an independent test set"]
    if len(truth) < 30:
        notices.append("Threshold optimization used fewer than 30 samples and may be unstable")
    return {
        "metric": metric,
        "best_threshold": float(best_threshold),
        "best_score": float(best_score),
        "positive_label": _python_label(labels[1]),
        "thresholds": [row["threshold"] for row in curve],
        "scores": [row["score"] if np.isfinite(row["score"]) else None for row in curve],
        "curve": curve,
        "n_candidates": len(curve),
        "n_samples": int(len(truth)),
        "warnings": notices,
    }


def _regression_core(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    residuals = y_true - y_pred
    mse_value = float(mean_squared_error(y_true, y_pred))
    nonzero = y_true != 0.0
    mape = float(np.mean(np.abs(residuals[nonzero] / y_true[nonzero])) * 100.0) if nonzero.any() else None
    if len(y_true) >= 2 and np.ptp(y_true) > 0.0:
        r2_value: float | None = float(r2_score(y_true, y_pred))
        explained: float | None = float(explained_variance_score(y_true, y_pred))
    else:
        r2_value = None
        explained = None
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse_value,
        "rmse": float(np.sqrt(mse_value)),
        "r2": r2_value,
        "mape": mape,
        "medae": float(median_absolute_error(y_true, y_pred)),
        "explained_variance": explained,
        "max_error": float(max_error(y_true, y_pred)),
    }


def compute_regression_metrics(
    y_true: Any,
    y_pred: Any,
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute regression metrics and percentile-bootstrap confidence intervals."""
    truth = _numeric_vector(y_true, name="y_true")
    predictions = _numeric_vector(y_pred, name="y_pred")
    if len(truth) != len(predictions):
        raise DataValidationError("y_true and y_pred must contain the same number of samples")
    level = _validate_confidence(confidence)
    bootstrap_count = _validate_bootstrap_count(1000, allow_zero=False)
    seed = validate_random_seed(42)
    core = _regression_core(truth, predictions)
    residuals = truth - predictions
    absolute_residuals = np.abs(residuals)
    summary = {
        "count": int(len(residuals)),
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else None,
        "median": float(np.median(residuals)),
        "min": float(np.min(residuals)),
        "q25": float(np.quantile(residuals, 0.25)),
        "q75": float(np.quantile(residuals, 0.75)),
        "max": float(np.max(residuals)),
        "mae": float(np.mean(absolute_residuals)),
        "medae": float(np.median(absolute_residuals)),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
    }
    notices: list[str] = []
    zero_count = int(np.count_nonzero(truth == 0.0))
    if zero_count:
        notices.append(
            f"MAPE is undefined for {zero_count} zero target(s); it was computed over the "
            f"{len(truth) - zero_count} non-zero target(s)"
        )
    if core["mape"] is None:
        notices.append("MAPE is undefined because every target is zero")
    if len(truth) < 2:
        notices.append("R-squared and explained variance require at least two samples")
    elif np.ptp(truth) == 0.0:
        notices.append("R-squared and explained variance are undefined because the target is constant")
    result: dict[str, Any] = {
        **core,
        "residuals": summary,
        "residuals_summary": dict(summary),
        "mape_defined_fraction": float(np.count_nonzero(truth != 0.0) / len(truth)),
        "confidence_intervals": {},
        "warnings": notices,
    }
    if len(truth) > 1:
        interval_data = bootstrap_confidence_interval(
            lambda indices: _regression_core(truth[indices], predictions[indices]),
            data=np.arange(len(truth)),
            confidence=level,
            n_bootstrap=bootstrap_count,
            seed=seed,
            callable_uses_indices=True,
        )
        result["confidence_intervals"] = {
            name: {"mean": values["mean"], "lower": values["lower"], "upper": values["upper"]}
            for name, values in interval_data["metric_intervals"].items()
            if result.get(name) is not None and values["lower"] is not None and values["upper"] is not None
        }
        result["warnings"].extend(interval_data["warnings"])
    else:
        result["warnings"].append("Bootstrap confidence intervals require at least two samples")
    return result


def compute_metrics(
    y_true: Any,
    y_pred: Any,
    y_prob: Any = None,
    *,
    task: str = "classification",
    **kwargs: Any,
) -> dict[str, Any]:
    """Dispatch to classification or regression metric computation."""
    if task == "classification":
        return compute_classification_metrics(y_true, y_pred, y_prob, **kwargs)
    if task == "regression":
        return compute_regression_metrics(y_true, y_pred, **kwargs)
    raise DataValidationError("task must be 'classification' or 'regression'")


def bootstrap_confidence_interval(
    values_or_metric: Any,
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
    data: Any = None,
    y_true: Any = None,
    y_pred: Any = None,
    callable_uses_indices: bool = False,
) -> dict[str, Any]:
    """Compute a percentile bootstrap interval for a mean or metric callable.

    For an array, the mean is bootstrapped. A callable is evaluated on complete
    resamples of ``data`` by default. Set ``callable_uses_indices=True`` when the
    callable accepts integer indices instead (used internally for paired metric
    computation). Alternatively supply ``y_true`` and optional ``y_pred`` to call
    a two-array metric directly. Undefined callable results are omitted and the
    number of valid resamples is reported.
    """
    level = _validate_confidence(confidence)
    count = _validate_bootstrap_count(n_bootstrap)
    seed = validate_random_seed(seed)
    notices: list[str] = []
    metric_intervals: dict[str, dict[str, float | None]] = {}
    is_callable = callable(values_or_metric)
    if is_callable:
        if y_true is not None:
            if y_pred is None:
                raise DataValidationError("y_pred is required when y_true is supplied to a metric callable")
            truth = np.asarray(y_true)
            predictions = np.asarray(y_pred)
            if truth.ndim != 1 or predictions.ndim != 1 or len(truth) != len(predictions) or len(truth) == 0:
                raise DataValidationError("y_true and y_pred must be aligned, non-empty vectors")
            sample_count = len(truth)

            def evaluate(indices: np.ndarray) -> Any:
                return values_or_metric(truth[indices], predictions[indices])

            def evaluate_full() -> Any:
                return values_or_metric(truth, predictions)

        elif data is not None:
            try:
                sample_source = np.asarray(data)
            except (TypeError, ValueError) as exc:
                raise DataValidationError("data must be a regular NumPy-compatible array") from exc
            if sample_source.ndim == 0 or len(sample_source) == 0:
                raise DataValidationError("data must contain at least one sample")
            sample_count = len(sample_source)

            def evaluate(indices: np.ndarray) -> Any:
                argument = indices if callable_uses_indices else sample_source[indices]
                return values_or_metric(argument)

            def evaluate_full() -> Any:
                argument = np.arange(sample_count) if callable_uses_indices else sample_source
                return values_or_metric(argument)

        else:
            raise DataValidationError("A callable requires data, or aligned y_true and y_pred arrays")
    else:
        try:
            numeric = np.asarray(values_or_metric, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("values must be numeric or a metric callable") from exc
        if numeric.ndim == 0:
            numeric = numeric.reshape(1)
        numeric = numeric.reshape(-1)
        finite_mask = np.isfinite(numeric)
        if not finite_mask.all():
            notices.append(f"Ignored {int((~finite_mask).sum())} non-finite bootstrap value(s)")
        numeric = numeric[finite_mask]
        if numeric.size == 0:
            raise DataValidationError("At least one finite value is required for bootstrapping")
        sample_count = len(numeric)
        rng = np.random.default_rng(seed)
        samples = np.empty(count, dtype=np.float64)
        for index in range(count):
            samples[index] = np.mean(numeric[rng.integers(0, sample_count, size=sample_count)])
        finite_samples = samples[np.isfinite(samples)]
        if finite_samples.size == 0:
            lower = upper = point = None
        else:
            alpha = (1.0 - level) / 2.0
            point = float(np.mean(numeric))
            lower = float(np.quantile(finite_samples, alpha))
            upper = float(np.quantile(finite_samples, 1.0 - alpha))
        if finite_samples.size < count:
            notices.append("Some bootstrap resamples had undefined means")
        return {
            "mean": point,
            "point_estimate": point,
            "lower": lower,
            "upper": upper,
            "ci_lower": lower,
            "ci_upper": upper,
            "confidence_interval": [lower, upper],
            "confidence": level,
            "n_bootstrap": count,
            "valid_bootstrap_samples": int(finite_samples.size),
            "method": "percentile bootstrap",
            "warnings": notices,
        }

    rng = np.random.default_rng(seed)
    bootstrap_values: list[Any] = []
    invalid_count = 0
    for _ in range(count):
        indices = rng.integers(0, sample_count, size=sample_count)
        try:
            value = evaluate(indices)
            if isinstance(value, dict):
                bootstrap_values.append({str(key): item for key, item in value.items()})
            elif value is None:
                invalid_count += 1
            else:
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError):
                    invalid_count += 1
                    continue
                if np.isfinite(numeric_value):
                    bootstrap_values.append(numeric_value)
                else:
                    invalid_count += 1
        except (ValueError, ArithmeticError, UndefinedMetricWarning):
            invalid_count += 1
    if invalid_count:
        notices.append(f"Omitted {invalid_count} bootstrap resample(s) with undefined metric values")

    if bootstrap_values and isinstance(bootstrap_values[0], dict):
        all_names = set().union(*(value.keys() for value in bootstrap_values if isinstance(value, dict)))
        point_values = evaluate_full()
        if not isinstance(point_values, dict):
            raise DataValidationError("Metric callable must consistently return a scalar or a mapping")
        alpha = (1.0 - level) / 2.0
        for name in sorted(all_names):
            finite_values = []
            for sampled in bootstrap_values:
                if not isinstance(sampled, dict) or name not in sampled:
                    continue
                try:
                    candidate = float(sampled[name])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(candidate):
                    finite_values.append(candidate)
            try:
                point_candidate = float(point_values.get(name))
            except (TypeError, ValueError):
                point_candidate = None
            if not finite_values:
                metric_intervals[name] = {"mean": None, "lower": None, "upper": None}
                continue
            metric_intervals[name] = {
                "mean": point_candidate if point_candidate is not None and np.isfinite(point_candidate) else float(np.mean(finite_values)),
                "lower": float(np.quantile(finite_values, alpha)),
                "upper": float(np.quantile(finite_values, 1.0 - alpha)),
            }
        return {
            "mean": None,
            "point_estimate": None,
            "lower": None,
            "upper": None,
            "confidence_interval": None,
            "metric_intervals": metric_intervals,
            "confidence": level,
            "n_bootstrap": count,
            "valid_bootstrap_samples": len(bootstrap_values),
            "method": "percentile bootstrap",
            "warnings": notices,
        }

    scalar_values = np.asarray([value for value in bootstrap_values if np.isscalar(value)], dtype=np.float64)
    scalar_values = scalar_values[np.isfinite(scalar_values)]
    try:
        point = float(evaluate_full())
        if not np.isfinite(point):
            point = None
    except (TypeError, ValueError, ArithmeticError, UndefinedMetricWarning):
        point = None
    if scalar_values.size:
        alpha = (1.0 - level) / 2.0
        lower = float(np.quantile(scalar_values, alpha))
        upper = float(np.quantile(scalar_values, 1.0 - alpha))
    else:
        lower = upper = None
        notices.append("No bootstrap resample produced a defined metric value")
    return {
        "mean": point,
        "point_estimate": point,
        "lower": lower,
        "upper": upper,
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence_interval": [lower, upper],
        "confidence": level,
        "n_bootstrap": count,
        "valid_bootstrap_samples": int(scalar_values.size),
        "method": "percentile bootstrap",
        "warnings": notices,
    }


def roc_curve_points(y_true: Any, y_score: Any) -> dict[str, Any]:
    """Return binary ROC curve coordinates and AUC as JSON-friendly lists."""
    truth = _as_vector(y_true, name="y_true")
    labels = _ordered_labels(truth)
    if len(labels) != 2:
        return {
            "fpr": [], "tpr": [], "thresholds": [], "roc_auc": None,
            "warnings": ["ROC curve is undefined unless y_true contains exactly two classes"],
        }
    scores, error = _binary_scores_for_auc(y_score, len(truth))
    if error:
        return {"fpr": [], "tpr": [], "thresholds": [], "roc_auc": None, "warnings": [error]}
    truth_binary = (truth == labels[1]).astype(int)
    false_positive, true_positive, thresholds = roc_curve(truth_binary, scores, pos_label=1)
    return {
        "fpr": false_positive.tolist(),
        "tpr": true_positive.tolist(),
        "thresholds": thresholds.tolist(),
        "roc_auc": float(roc_auc_score(truth_binary, scores)),
        "warnings": [],
    }


def precision_recall_curve_points(y_true: Any, y_score: Any) -> dict[str, Any]:
    """Return binary precision-recall coordinates and average precision."""
    truth = _as_vector(y_true, name="y_true")
    labels = _ordered_labels(truth)
    if len(labels) != 2:
        return {
            "precision": [], "recall": [], "thresholds": [], "average_precision": None,
            "warnings": ["Precision-recall curve is undefined unless y_true contains exactly two classes"],
        }
    scores, error = _binary_scores_for_auc(y_score, len(truth))
    if error:
        return {
            "precision": [], "recall": [], "thresholds": [], "average_precision": None,
            "warnings": [error],
        }
    truth_binary = (truth == labels[1]).astype(int)
    precision, recall, thresholds = precision_recall_curve(truth_binary, scores, pos_label=1)
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "thresholds": thresholds.tolist(),
        "average_precision": float(average_precision_score(truth_binary, scores)),
        "warnings": [],
    }


def confusion_matrix_data(
    y_true: Any,
    y_pred: Any,
    labels: Any = None,
    *,
    normalize: str | None = None,
) -> dict[str, Any]:
    """Return a labeled confusion matrix, optionally row-normalized."""
    truth, predictions = _aligned_vectors(y_true, y_pred)
    if labels is None:
        ordered = _ordered_labels(truth, predictions)
    else:
        ordered = np.asarray(labels)
        if ordered.ndim != 1 or ordered.size == 0:
            raise DataValidationError("labels must be a non-empty one-dimensional array")
    if normalize not in {None, "true", "pred", "all"}:
        raise DataValidationError("normalize must be None, 'true', 'pred', or 'all'")
    matrix = confusion_matrix(truth, predictions, labels=ordered, normalize=normalize)
    return {
        "confusion_matrix": matrix.tolist(),
        "labels": [_python_label(label) for label in ordered],
        "normalize": normalize,
    }
