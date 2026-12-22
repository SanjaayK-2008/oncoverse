from __future__ import annotations

from numbers import Integral
from typing import Any
import warnings

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import label_binarize

from ..core.exceptions import DataValidationError
from .metrics import (
    _as_vector,
    _inspect_probability_array,
    _multiclass_probability_inputs,
    _ordered_labels,
)


__all__ = [
    "calibration_curve_data",
    "expected_calibration_error",
    "brier_score_skill",
    "calibration_metrics",
]


def _validate_bins(n_bins: int) -> int:
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, Integral) or int(n_bins) < 1:
        raise DataValidationError("n_bins must be a positive integer")
    return int(n_bins)


def _calibration_inputs(
    y_true: Any,
    y_prob: Any,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, str | None]:
    truth = _as_vector(y_true, name="y_true")
    labels = _ordered_labels(truth)
    probabilities, error = _inspect_probability_array(y_prob, len(truth), name="y_prob")
    if error:
        return "invalid", truth, labels, np.empty((len(truth), 0)), None, error
    if len(labels) == 2 and probabilities.shape[1] in {1, 2}:
        if probabilities.shape[1] == 2 and not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
            return "invalid", truth, labels, probabilities, None, "two-column y_prob rows must sum to one"
        positive = probabilities[:, 0] if probabilities.shape[1] == 1 else probabilities[:, 1]
        return "binary", truth, labels, probabilities, positive, None
    if len(labels) > 2:
        if probabilities.shape[1] != len(labels):
            return "invalid", truth, labels, probabilities, None, "multiclass y_prob must have one column per class"
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
            return "invalid", truth, labels, probabilities, None, "multiclass y_prob rows must sum to one"
        return "multiclass", truth, labels, probabilities, None, None
    return "invalid", truth, labels, probabilities, None, "calibration requires a target containing at least two classes"


def _bin_curve(values: np.ndarray, outcomes: np.ndarray, *, n_bins: int, strategy: str) -> dict[str, list[Any]]:
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        assignments = np.searchsorted(edges[1:-1], values, side="right")
    elif strategy == "quantile":
        edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
        if edges.size == 1:
            edges = np.asarray([edges[0], min(1.0, edges[0] + 1.0)])
        assignments = np.searchsorted(edges[1:-1], values, side="right")
    else:
        raise DataValidationError("strategy must be 'uniform' or 'quantile'")
    assignments = np.clip(assignments, 0, len(edges) - 2)
    fraction_positive: list[float] = []
    mean_predicted: list[float] = []
    counts: list[int] = []
    lower_edges: list[float] = []
    upper_edges: list[float] = []
    for index in range(len(edges) - 1):
        mask = assignments == index
        count = int(mask.sum())
        if count == 0:
            continue
        counts.append(count)
        fraction_positive.append(float(np.mean(outcomes[mask])))
        mean_predicted.append(float(np.mean(values[mask])))
        lower_edges.append(float(edges[index]))
        upper_edges.append(float(edges[index + 1]))
    return {
        "fraction_of_positives": fraction_positive,
        "mean_predicted_value": mean_predicted,
        "prob_true": fraction_positive,
        "prob_pred": mean_predicted,
        "bin_counts": counts,
        "bin_lower_edges": lower_edges,
        "bin_upper_edges": upper_edges,
    }


def calibration_curve_data(
    y_true: Any,
    y_prob: Any,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict[str, Any]:
    """Return observed binary calibration or multiclass top-label calibration."""
    bins = _validate_bins(n_bins)
    if strategy not in {"uniform", "quantile"}:
        raise DataValidationError("strategy must be 'uniform' or 'quantile'")
    kind, truth, labels, _, positive, error = _calibration_inputs(y_true, y_prob)
    if error:
        return {
            "fraction_of_positives": [], "mean_predicted_value": [],
            "prob_true": [], "prob_pred": [], "bin_counts": [],
            "bin_lower_edges": [], "bin_upper_edges": [],
            "n_bins": bins, "strategy": strategy, "kind": kind,
            "warnings": [error],
        }
    if kind == "binary":
        values = positive
        outcomes = (truth == labels[1]).astype(float)
    else:
        # A top-label reliability curve is well-defined for multiclass models and
        # avoids inventing a single positive class.
        raw_probabilities, raw_error = _multiclass_probability_inputs(truth, y_prob, labels)
        if raw_error:
            return {
                "fraction_of_positives": [], "mean_predicted_value": [],
                "prob_true": [], "prob_pred": [], "bin_counts": [],
                "bin_lower_edges": [], "bin_upper_edges": [],
                "n_bins": bins, "strategy": strategy, "kind": kind,
                "warnings": [raw_error],
            }
        predicted_indices = np.argmax(raw_probabilities, axis=1)
        values = np.max(raw_probabilities, axis=1)
        outcomes = (truth == labels[predicted_indices]).astype(float)
    curve = _bin_curve(values, outcomes, n_bins=bins, strategy=strategy)
    return {
        **curve,
        "n_bins": bins,
        "strategy": strategy,
        "kind": kind,
        "labels": [label.item() if isinstance(label, np.generic) else label for label in labels],
        "warnings": [],
    }


def expected_calibration_error(
    y_true: Any,
    y_prob: Any,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float | None:
    """Return expected calibration error (ECE), or None when undefined."""
    curve = calibration_curve_data(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    if curve["warnings"]:
        warnings.warn("; ".join(curve["warnings"]), RuntimeWarning, stacklevel=2)
        return None
    counts = np.asarray(curve["bin_counts"], dtype=float)
    if counts.sum() == 0:
        return None
    observed = np.asarray(curve["fraction_of_positives"], dtype=float)
    predicted = np.asarray(curve["mean_predicted_value"], dtype=float)
    return float(np.sum(counts / counts.sum() * np.abs(observed - predicted)))


def brier_score_skill(
    y_true: Any,
    y_prob: Any,
    *,
    reference_probabilities: Any = None,
    reference_score: float | None = None,
) -> dict[str, Any]:
    """Compute Brier skill relative to climatology or supplied reference scores.

    Skill is ``1 - model_brier / reference_brier``. It is undefined when the
    reference Brier score is zero, because no finite skill can be calculated.
    """
    kind, truth, labels, _, positive, error = _calibration_inputs(y_true, y_prob)
    if error:
        return {
            "brier_score": None, "brier": None,
            "reference_brier_score": None, "brier_skill_score": None,
            "skill_score": None, "warnings": [error],
        }
    if kind == "binary":
        binary_truth = (truth == labels[1]).astype(int)
        model_brier = float(brier_score_loss(binary_truth, positive, pos_label=1))
        if reference_probabilities is not None:
            reference, reference_error = _inspect_probability_array(
                reference_probabilities, len(truth), name="reference_probabilities"
            )
            if reference_error:
                return {
                    "brier_score": model_brier, "brier": model_brier,
                    "reference_brier_score": None, "brier_skill_score": None,
                    "skill_score": None, "warnings": [reference_error],
                }
            if reference.shape[1] == 1:
                reference_positive = reference[:, 0]
            elif reference.shape[1] == 2:
                if not np.allclose(reference.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
                    return {
                        "brier_score": model_brier, "brier": model_brier,
                        "reference_brier_score": None, "brier_skill_score": None,
                        "skill_score": None, "warnings": ["reference_probabilities rows must sum to one"],
                    }
                reference_positive = reference[:, 1]
            else:
                return {
                    "brier_score": model_brier, "brier": model_brier,
                    "reference_brier_score": None, "brier_skill_score": None,
                    "skill_score": None, "warnings": ["reference_probabilities must have one or two columns"],
                }
            reference_brier = float(brier_score_loss(binary_truth, reference_positive, pos_label=1))
        elif reference_score is not None:
            try:
                reference_brier = float(reference_score)
            except (TypeError, ValueError):
                reference_brier = np.nan
        else:
            climatology = float(np.mean(binary_truth))
            reference_brier = float(brier_score_loss(binary_truth, np.full(len(truth), climatology), pos_label=1))
    else:
        probabilities, probability_error = _multiclass_probability_inputs(truth, y_prob, labels)
        if probability_error:
            return {
                "brier_score": None, "brier": None,
                "reference_brier_score": None, "brier_skill_score": None,
                "skill_score": None, "warnings": [probability_error],
            }
        one_hot = label_binarize(truth, classes=labels)
        model_brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
        if reference_probabilities is not None:
            reference, reference_error = _multiclass_probability_inputs(truth, reference_probabilities, labels)
            if reference_error:
                return {
                    "brier_score": model_brier, "brier": model_brier,
                    "reference_brier_score": None, "brier_skill_score": None,
                    "skill_score": None, "warnings": [reference_error],
                }
            reference_brier = float(np.mean(np.sum((reference - one_hot) ** 2, axis=1)))
        elif reference_score is not None:
            try:
                reference_brier = float(reference_score)
            except (TypeError, ValueError):
                reference_brier = np.nan
        else:
            prevalence = np.asarray([(truth == label).mean() for label in labels])
            reference_brier = float(np.mean(np.sum((np.tile(prevalence, (len(truth), 1)) - one_hot) ** 2, axis=1)))
    notices: list[str] = []
    if not np.isfinite(reference_brier) or reference_brier < 0:
        notices.append("Reference Brier score must be a finite non-negative number")
        skill = None
    elif reference_brier <= np.finfo(float).eps:
        notices.append("Brier skill is undefined because the reference Brier score is zero")
        skill = None
    else:
        skill = float(1.0 - model_brier / reference_brier)
    return {
        "brier_score": model_brier,
        "brier": model_brier,
        "reference_brier_score": reference_brier,
        "brier_skill_score": skill,
        "skill_score": skill,
        "warnings": notices,
    }


def calibration_metrics(
    y_true: Any,
    y_prob: Any,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict[str, Any]:
    """Collect calibration curve, ECE, maximum calibration error, and Brier scores."""
    curve = calibration_curve_data(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    skill = brier_score_skill(y_true, y_prob)
    notices = list(curve["warnings"]) + list(skill["warnings"])
    if curve["warnings"]:
        return {
            "calibration_curve": curve,
            "expected_calibration_error": None,
            "maximum_calibration_error": None,
            "brier_score": None,
            "log_loss": None,
            "brier_skill_score": None,
            "warnings": notices,
        }
    counts = np.asarray(curve["bin_counts"], dtype=float)
    observed = np.asarray(curve["fraction_of_positives"], dtype=float)
    predicted = np.asarray(curve["mean_predicted_value"], dtype=float)
    gaps = np.abs(observed - predicted)
    ece = float(np.sum(counts / counts.sum() * gaps)) if counts.sum() else None
    mce = float(np.max(gaps)) if gaps.size else None
    kind, truth, labels, _, positive, _ = _calibration_inputs(y_true, y_prob)
    try:
        if kind == "binary":
            loss_value = float(log_loss((truth == labels[1]).astype(int), positive, labels=[0, 1]))
            brier_value = float(brier_score_loss((truth == labels[1]).astype(int), positive, pos_label=1))
        else:
            probabilities, _ = _multiclass_probability_inputs(truth, y_prob, labels)
            loss_value = float(log_loss(truth, probabilities, labels=labels))
            one_hot = label_binarize(truth, classes=labels)
            brier_value = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    except ValueError as exc:
        notices.append(f"Log loss is unavailable: {exc}")
        loss_value = None
        brier_value = None
    return {
        "calibration_curve": curve,
        "expected_calibration_error": ece,
        "maximum_calibration_error": mce,
        "ece": ece,
        "mce": mce,
        "brier_score": brier_value,
        "log_loss": loss_value,
        "brier_skill_score": skill["brier_skill_score"],
        "warnings": notices,
    }
