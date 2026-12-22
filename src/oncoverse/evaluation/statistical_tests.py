from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    max_error,
    mean_absolute_error,
    matthews_corrcoef,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)

from ..core.exceptions import DataValidationError
from ..random_seeds import validate_random_seed
from .metrics import (
    _as_vector,
    _inspect_probability_array,
    _ordered_labels,
    _probability_metrics,
    _validate_bootstrap_count,
    _validate_confidence,
)


__all__ = ["paired_bootstrap_test", "compare_models"]


_REGRESSION_METRICS = {"mae", "mse", "rmse", "r2", "medae", "max_error", "explained_variance"}
_CLASSIFICATION_METRICS = {
    "accuracy", "balanced_accuracy", "precision", "recall", "f1", "sensitivity",
    "specificity", "mcc", "roc_auc", "pr_auc", "brier", "log_loss",
}
_METRIC_ALIASES = {
    "auc": "roc_auc",
    "roc-auc": "roc_auc",
    "average_precision": "pr_auc",
    "average precision": "pr_auc",
    "ap": "pr_auc",
    "acc": "accuracy",
    "balanced accuracy": "balanced_accuracy",
    "f1_score": "f1",
    "mse": "mse",
    "rmse": "rmse",
}


def _normalize_metric(metric: str) -> str:
    if not isinstance(metric, str):
        raise DataValidationError("metric must be a string")
    normalized = _METRIC_ALIASES.get(metric.strip().lower(), metric.strip().lower())
    if normalized not in _REGRESSION_METRICS | _CLASSIFICATION_METRICS:
        supported = ", ".join(sorted(_REGRESSION_METRICS | _CLASSIFICATION_METRICS))
        raise DataValidationError(f"Unsupported metric '{metric}'. Supported metrics: {supported}")
    return normalized


def _array_length(values: Any, *, name: str) -> int:
    if values is None:
        raise DataValidationError(f"{name} must not be None")
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must be a regular array") from exc
    if array.ndim == 0 or array.shape[0] == 0:
        raise DataValidationError(f"{name} must contain at least one sample")
    if array.ndim > 2:
        raise DataValidationError(f"{name} must be one- or two-dimensional")
    return int(array.shape[0])


def _class_labels_from_predictions(predictions: Any, y_true: np.ndarray) -> np.ndarray:
    array = np.asarray(predictions)
    if array.ndim == 2 and array.shape[1] > 1:
        labels = _ordered_labels(y_true)
        if array.shape[1] != len(labels):
            raise DataValidationError("Prediction probabilities must have one column per target class")
        return labels[np.argmax(array, axis=1)]
    return _as_vector(predictions, name="predictions")


def _macro_specificity(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> float | None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    total = matrix.sum()
    if total == 0:
        return None
    diagonal = np.diag(matrix)
    actual_positive = matrix.sum(axis=1)
    predicted_positive = matrix.sum(axis=0)
    actual_negative = total - actual_positive
    true_negative = total - actual_positive - predicted_positive + diagonal
    values = np.divide(
        true_negative,
        actual_negative,
        out=np.full(len(labels), np.nan, dtype=float),
        where=actual_negative > 0,
    )
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def _metric_value(
    y_true: np.ndarray,
    predictions: Any,
    probabilities: Any,
    metric: str,
) -> tuple[float | None, str | None]:
    if metric in _REGRESSION_METRICS:
        truth = _as_vector(y_true, name="y_true")
        pred = _as_vector(predictions, name="predictions")
        if len(truth) != len(pred):
            raise DataValidationError("y_true and predictions must be aligned")
        try:
            truth_numeric = np.asarray(truth, dtype=np.float64)
            pred_numeric = np.asarray(pred, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("Regression metrics require numeric targets and predictions") from exc
        if not np.isfinite(truth_numeric).all() or not np.isfinite(pred_numeric).all():
            raise DataValidationError("Regression targets and predictions must be finite")
        if metric == "mae":
            return float(mean_absolute_error(truth_numeric, pred_numeric)), None
        if metric == "mse":
            return float(mean_squared_error(truth_numeric, pred_numeric)), None
        if metric == "rmse":
            return float(np.sqrt(mean_squared_error(truth_numeric, pred_numeric))), None
        if metric == "medae":
            return float(median_absolute_error(truth_numeric, pred_numeric)), None
        if metric == "max_error":
            return float(max_error(truth_numeric, pred_numeric)), None
        if len(truth_numeric) < 2:
            return None, f"{metric} is undefined with fewer than two samples"
        if np.ptp(truth_numeric) == 0.0:
            return None, f"{metric} is undefined for a constant target"
        if metric == "r2":
            return float(r2_score(truth_numeric, pred_numeric)), None
        return float(explained_variance_score(truth_numeric, pred_numeric)), None

    labels = _ordered_labels(y_true)
    if metric in {"roc_auc", "pr_auc", "brier", "log_loss"}:
        # Score vectors are valid for binary AUC but are never substituted for
        # a multiclass probability matrix.
        probability_values, notices = _probability_metrics(
            y_true,
            labels,
            y_prob=probabilities,
            y_score=None if probabilities is not None else predictions,
            average="macro",
        )
        key = "pr_auc" if metric == "pr_auc" else ("brier" if metric == "brier" else metric)
        value = probability_values[key]
        return value, ("; ".join(notices) if value is None and notices else None)

    pred = _class_labels_from_predictions(predictions, y_true)
    if len(pred) != len(y_true):
        raise DataValidationError("y_true and predictions must be aligned")
    labels_with_predictions = _ordered_labels(y_true, pred)
    if metric == "accuracy":
        return float(accuracy_score(y_true, pred)), None
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, pred)), None
    if metric == "specificity":
        value = _macro_specificity(y_true, pred, labels_with_predictions)
        return value, None if value is not None else "specificity is undefined"
    if metric == "mcc":
        value = float(matthews_corrcoef(y_true, pred)) if len(labels_with_predictions) >= 2 else None
        return value, None if value is not None else "MCC is undefined with fewer than two classes"
    average = "binary" if len(labels_with_predictions) == 2 else "macro"
    kwargs: dict[str, Any] = {"average": average, "zero_division": 0}
    if average == "binary":
        kwargs["pos_label"] = labels_with_predictions[1]
    if metric == "precision":
        return float(precision_score(y_true, pred, **kwargs)), None
    if metric in {"recall", "sensitivity"}:
        return float(recall_score(y_true, pred, **kwargs)), None
    return float(f1_score(y_true, pred, **kwargs)), None


def paired_bootstrap_test(
    y_true: Any,
    predictions_a: Any,
    predictions_b: Any,
    *,
    metric: str = "roc_auc",
    probabilities_a: Any = None,
    probabilities_b: Any = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare two models on identical bootstrap resamples.

    The observed difference is model A minus model B. The two-sided bootstrap
    p-value uses the proportion of resampled differences on either side of zero.
    Undefined observed metrics or resamples are reported rather than replaced.
    """
    truth = _as_vector(y_true, name="y_true")
    metric = _normalize_metric(metric)
    count = _validate_bootstrap_count(n_bootstrap)
    level = _validate_confidence(confidence)
    seed = validate_random_seed(seed)
    length_a = _array_length(predictions_a, name="predictions_a")
    length_b = _array_length(predictions_b, name="predictions_b")
    if len(truth) != length_a or len(truth) != length_b:
        raise DataValidationError("y_true, predictions_a, and predictions_b must have equal sample counts")
    for name, probabilities in (("probabilities_a", probabilities_a), ("probabilities_b", probabilities_b)):
        if probabilities is not None:
            inspected, error = _inspect_probability_array(probabilities, len(truth), name=name)
            if error:
                raise DataValidationError(error)

    notices: list[str] = []
    observed_a, error_a = _metric_value(truth, predictions_a, probabilities_a, metric)
    observed_b, error_b = _metric_value(truth, predictions_b, probabilities_b, metric)
    if error_a:
        notices.append(f"Model A: {error_a}")
    if error_b:
        notices.append(f"Model B: {error_b}")
    observed_difference = (
        float(observed_a - observed_b)
        if observed_a is not None and observed_b is not None and np.isfinite(observed_a) and np.isfinite(observed_b)
        else None
    )
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    invalid_count = 0
    for _ in range(count):
        indices = rng.integers(0, len(truth), size=len(truth))
        sampled_truth = truth[indices]
        try:
            value_a, _ = _metric_value(
                sampled_truth,
                np.asarray(predictions_a)[indices],
                None if probabilities_a is None else np.asarray(probabilities_a)[indices],
                metric,
            )
            value_b, _ = _metric_value(
                sampled_truth,
                np.asarray(predictions_b)[indices],
                None if probabilities_b is None else np.asarray(probabilities_b)[indices],
                metric,
            )
            if value_a is None or value_b is None or not np.isfinite(value_a) or not np.isfinite(value_b):
                invalid_count += 1
                continue
            difference = float(value_a - value_b)
            if np.isfinite(difference):
                differences.append(difference)
            else:
                invalid_count += 1
        except (ValueError, ArithmeticError):
            invalid_count += 1
    if invalid_count:
        notices.append(f"Omitted {invalid_count} bootstrap resample(s) with undefined metric values")
    difference_values = np.asarray(differences, dtype=float)
    if difference_values.size:
        alpha = (1.0 - level) / 2.0
        lower = float(np.quantile(difference_values, alpha))
        upper = float(np.quantile(difference_values, 1.0 - alpha))
        if observed_difference is not None:
            p_value = float(min(1.0, 2.0 * min(np.mean(difference_values <= 0.0), np.mean(difference_values >= 0.0))))
        else:
            p_value = None
            notices.append("The p-value is undefined because an observed model metric is undefined")
    else:
        lower = upper = p_value = None
        notices.append("No bootstrap resample produced a defined paired difference")
    return {
        "metric": metric,
        "observed_a": observed_a,
        "observed_b": observed_b,
        "observed_difference": observed_difference,
        "difference": observed_difference,
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence_interval": [lower, upper],
        "confidence": level,
        "p_value": p_value,
        "p_value_raw": p_value,
        "n_bootstrap": count,
        "valid_bootstrap_samples": int(difference_values.size),
        "method": "paired percentile bootstrap with two-sided sign-proportion p-value",
        "warnings": notices,
    }


def _extract_result(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        truth = next((value[key] for key in ("y_true", "true_labels", "targets", "target") if key in value), None)
        predictions = next(
            (value[key] for key in ("y_pred", "predictions", "prediction", "predicted", "pred") if key in value),
            None,
        )
        probabilities = next(
            (value[key] for key in ("y_prob", "probabilities", "probability", "proba") if key in value),
            None,
        )
        scores = next((value[key] for key in ("scores", "score_vector", "metric_values") if key in value), None)
        return {"y_true": truth, "predictions": predictions, "probabilities": probabilities, "scores": scores}
    return {"y_true": None, "predictions": value, "probabilities": None, "scores": value}


def _score_vector(value: Any, *, name: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} scores must be numeric") from exc
    if vector.ndim == 2 and vector.shape[1] == 1:
        vector = vector[:, 0]
    if vector.ndim != 1 or vector.size == 0:
        raise DataValidationError(f"{name} scores must be a non-empty vector")
    if not np.isfinite(vector).all():
        raise DataValidationError(f"{name} scores must not contain NaN or infinite values")
    return vector


def compare_models(
    results: Mapping[str, Any],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    y_true: Any = None,
    metric: str = "roc_auc",
) -> dict[str, Any]:
    """Pairwise compare models with paired bootstrap and Bonferroni correction.

    With ``y_true`` (or per-model mappings containing ``y_true``), values are
    prediction arrays and ``metric`` controls the comparison. Without targets,
    values are interpreted as aligned per-observation score vectors (higher is
    better) and their means are compared. Each pairwise p-value is adjusted for
    the number of valid pairwise comparisons.
    """
    if not isinstance(results, Mapping) or len(results) < 2:
        raise DataValidationError("results must map at least two model names to predictions or scores")
    count = _validate_bootstrap_count(n_bootstrap)
    seed = validate_random_seed(seed)
    extracted = {str(name): _extract_result(value) for name, value in results.items()}
    if len(extracted) != len(results):
        raise DataValidationError("Model names must be unique after conversion to strings")
    names = list(extracted)
    target_truth = None if y_true is None else _as_vector(y_true, name="y_true")
    available_truths = [payload["y_true"] for payload in extracted.values() if payload["y_true"] is not None]
    if target_truth is None and available_truths:
        if len(available_truths) != len(names):
            raise DataValidationError("Every model must provide y_true, or y_true must be supplied once")
        target_truth = _as_vector(available_truths[0], name="y_true")
        for truth in available_truths[1:]:
            candidate = _as_vector(truth, name="y_true")
            if len(candidate) != len(target_truth) or not np.array_equal(candidate, target_truth):
                raise DataValidationError("Per-model y_true arrays must be aligned and identical")
    notices: list[str] = []
    comparisons: list[dict[str, Any]] = []

    if target_truth is not None:
        normalized_metric = _normalize_metric(metric)
        for name, payload in extracted.items():
            if payload["y_true"] is not None:
                candidate = _as_vector(payload["y_true"], name="y_true")
                if len(candidate) != len(target_truth) or not np.array_equal(candidate, target_truth):
                    raise DataValidationError("Per-model y_true arrays must match the shared y_true")
            if payload["predictions"] is None:
                raise DataValidationError(f"Model '{name}' does not contain predictions")
            if _array_length(payload["predictions"], name=f"{name} predictions") != len(target_truth):
                raise DataValidationError(f"Model '{name}' predictions are not aligned with y_true")
        for index, name_a in enumerate(names):
            for name_b in names[index + 1:]:
                result = paired_bootstrap_test(
                    target_truth,
                    extracted[name_a]["predictions"],
                    extracted[name_b]["predictions"],
                    metric=normalized_metric,
                    probabilities_a=extracted[name_a]["probabilities"],
                    probabilities_b=extracted[name_b]["probabilities"],
                    n_bootstrap=count,
                    seed=(seed + index * max(1, len(names)) + names.index(name_b)) % (2**32),
                    confidence=0.95,
                )
                record = {"model_a": name_a, "model_b": name_b, **result}
                comparisons.append(record)
                notices.extend(f"{name_a} vs {name_b}: {notice}" for notice in result["warnings"])
        metric_label = normalized_metric
        method = result["method"] if comparisons else "paired bootstrap"
    else:
        vectors: dict[str, np.ndarray] = {}
        for name, payload in extracted.items():
            score_source = payload["scores"] if payload["scores"] is not None else payload["predictions"]
            if score_source is None:
                raise DataValidationError(f"Model '{name}' does not contain a score vector")
            vectors[name] = _score_vector(score_source, name=name)
        lengths = {len(vector) for vector in vectors.values()}
        if len(lengths) != 1:
            raise DataValidationError("All model score vectors must have the same length for paired comparison")
        sample_count = lengths.pop()
        rng = np.random.default_rng(seed)
        for index, name_a in enumerate(names):
            for name_b in names[index + 1:]:
                scores_a = vectors[name_a]
                scores_b = vectors[name_b]
                observed_a = float(np.mean(scores_a))
                observed_b = float(np.mean(scores_b))
                observed_difference = observed_a - observed_b
                differences = np.empty(count, dtype=float)
                for bootstrap_index in range(count):
                    indices = rng.integers(0, sample_count, size=sample_count)
                    differences[bootstrap_index] = float(np.mean(scores_a[indices]) - np.mean(scores_b[indices]))
                alpha = 0.025
                lower = float(np.quantile(differences, alpha))
                upper = float(np.quantile(differences, 1.0 - alpha))
                p_value = float(min(1.0, 2.0 * min(np.mean(differences <= 0.0), np.mean(differences >= 0.0))))
                comparisons.append({
                    "model_a": name_a,
                    "model_b": name_b,
                    "metric": "mean_score",
                    "observed_a": observed_a,
                    "observed_b": observed_b,
                    "observed_difference": observed_difference,
                    "difference": observed_difference,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "confidence_interval": [lower, upper],
                    "confidence": 0.95,
                    "p_value": p_value,
                    "p_value_raw": p_value,
                    "n_bootstrap": count,
                    "valid_bootstrap_samples": count,
                    "method": "paired bootstrap of mean per-observation scores",
                    "warnings": [],
                })
        metric_label = "mean_score"
        method = "paired bootstrap of aligned score-vector means"

    valid_p_values = [
        record["p_value"] for record in comparisons
        if record["p_value"] is not None and np.isfinite(record["p_value"])
    ]
    multiplier = len(valid_p_values)
    for record in comparisons:
        raw_p = record["p_value"]
        adjusted = float(min(1.0, raw_p * multiplier)) if raw_p is not None and np.isfinite(raw_p) else None
        record["adjusted_p_value"] = adjusted
        record["p_value_adjusted"] = adjusted
        record["bonferroni_correction"] = "Bonferroni"
        record["bonferroni_factor"] = multiplier
    pairwise = {f"{record['model_a']}_vs_{record['model_b']}": record for record in comparisons}
    return {
        "metric": metric_label,
        "pairwise": pairwise,
        "comparisons": comparisons,
        "pairwise_results": pairwise,
        "n_comparisons": len(comparisons),
        "n_valid_p_values": multiplier,
        "correction": "Bonferroni",
        "method": method,
        "warnings": notices,
    }
