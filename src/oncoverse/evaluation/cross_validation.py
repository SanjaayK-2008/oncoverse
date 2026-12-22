from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    check_cv,
)

from ..core.exceptions import DataValidationError, ModelError
from ..random_seeds import validate_random_seed
from .metrics import _as_vector, _ordered_labels, _regression_core, compute_classification_metrics


__all__ = ["cross_validate_model", "summarize_cv_results"]


def _subset(values: Any, indices: np.ndarray) -> Any:
    if isinstance(values, (pd.DataFrame, pd.Series)):
        return values.iloc[indices]
    return values[indices]


def _make_splitter(
    y: np.ndarray,
    *,
    task: str,
    cv: Any,
    groups: np.ndarray | None,
    seed: int,
) -> tuple[Any, int]:
    sample_count = len(y)
    if cv is None:
        folds = 5
    elif isinstance(cv, Integral) and not isinstance(cv, (bool, np.bool_)):
        folds = int(cv)
    else:
        folds = -1
    if folds != -1:
        if folds < 2:
            raise DataValidationError("cv must be at least 2")
        if folds > sample_count:
            raise DataValidationError("cv cannot exceed the number of samples")
        if groups is not None:
            unique_groups = np.unique(groups).size
            if unique_groups < folds:
                raise DataValidationError("cv cannot exceed the number of distinct groups")
            if task == "classification":
                return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed), folds
            return GroupKFold(n_splits=folds), folds
        if task == "classification":
            _, counts = np.unique(y, return_counts=True)
            if counts.min() >= 2:
                return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed), folds
            return KFold(n_splits=folds, shuffle=True, random_state=seed), folds
        return KFold(n_splits=folds, shuffle=True, random_state=seed), folds
    try:
        splitter = check_cv(cv, y=y, classifier=task == "classification")
        splits = list(splitter.split(np.zeros((sample_count, 1)), y, groups))
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Invalid cross-validation splitter: {exc}") from exc
    if len(splits) < 2:
        raise DataValidationError("Cross-validation requires at least two folds")
    return splitter, len(splits)


def _scorers(scoring: Any, estimator: Any) -> tuple[dict[str, Any], dict[str, int]]:
    if scoring is None:
        return {}, {}
    if isinstance(scoring, Mapping):
        requested = list(scoring.items())
    elif isinstance(scoring, (list, tuple)):
        requested = [(str(item), item) for item in scoring]
    elif isinstance(scoring, str):
        requested = [(scoring, scoring)]
    else:
        requested = [(getattr(scoring, "__name__", "score"), scoring)]
    output: dict[str, Any] = {}
    directions: dict[str, int] = {}
    for name, definition in requested:
        try:
            scorer = get_scorer(definition)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"Invalid scoring definition for '{name}': {exc}") from exc
        output[name] = scorer
        # sklearn scorers are always interpreted as "higher is better";
        # neg_* scorers already encode lower-is-better metrics.
        directions[name] = 1
    return output, directions


def _finite_number(value: Any) -> bool:
    try:
        return value is not None and np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _select_best_fold(
    folds: list[dict[str, Any]],
    *,
    task: str,
    preferred: str | None = None,
    direction: int = 1,
) -> int | None:
    if not folds:
        return None
    candidates: list[tuple[str, int]] = []
    if preferred:
        candidates.append((preferred, direction))
    if task == "classification":
        candidates.extend((name, 1) for name in ("roc_auc", "f1", "accuracy", "balanced_accuracy"))
    else:
        candidates.extend((name, -1) for name in ("rmse", "mae", "mse", "max_error"))
        candidates.extend((name, 1) for name in ("r2", "explained_variance"))
    for metric, sign in candidates:
        values: list[tuple[int, float]] = []
        for index, fold in enumerate(folds):
            if metric in fold.get("scores", {}):
                value = fold["scores"][metric]
            else:
                value = fold.get(metric)
            if _finite_number(value):
                values.append((index, float(value)))
        if values:
            return (max if sign > 0 else min)(values, key=lambda item: item[1])[0]
    return None


def cross_validate_model(
    model: Any,
    X: Any,
    y: Any,
    *,
    task: str = "classification",
    cv: int | Any = 5,
    scoring: Any = None,
    groups: Any = None,
    seed: int = 42,
    return_estimator: bool = False,
) -> dict[str, Any]:
    """Cross-validate an sklearn-compatible estimator and report fold metrics.

    Classification uses stratified folds when class counts permit it. Grouped
    classification uses stratified group folds so groups never cross the
    train/validation boundary. Probability-dependent fold metrics are left as
    None when an estimator does not support ``predict_proba``.
    """
    if task not in {"classification", "regression"}:
        raise DataValidationError("task must be 'classification' or 'regression'")
    if X is None or len(X) == 0:
        raise DataValidationError("X must contain at least one sample")
    targets = _as_vector(y, name="y")
    if len(X) != len(targets):
        raise DataValidationError("X and y must contain the same number of samples")
    seed = validate_random_seed(seed)
    group_values = None
    if groups is not None:
        group_values = _as_vector(groups, name="groups")
        if len(group_values) != len(targets):
            raise DataValidationError("groups and y must contain the same number of samples")
    splitter, n_splits = _make_splitter(
        targets, task=task, cv=cv, groups=group_values, seed=seed
    )
    with warnings.catch_warnings(record=True) as split_warnings:
        warnings.simplefilter("always")
        splits = list(splitter.split(X, targets, group_values))
    notices = [str(item.message) for item in split_warnings]
    fold_metrics: list[dict[str, Any]] = []
    fold_scores: list[dict[str, Any]] = []
    estimators: list[Any] = []
    predictions: list[np.ndarray] = []
    prediction_slots: list[Any] = [None] * len(targets)
    probability_folds: list[np.ndarray] = []
    test_index_folds: list[np.ndarray] = []
    class_orders: list[np.ndarray] = []
    probability_unavailable = False

    for fold_index, (train_indices, test_indices) in enumerate(splits, start=1):
        if len(train_indices) == 0 or len(test_indices) == 0:
            raise DataValidationError("Every cross-validation fold needs training and validation samples")
        try:
            estimator = clone(model)
        except TypeError as exc:
            raise ModelError("model must be an sklearn-compatible estimator exposing get_params") from exc
        X_train = _subset(X, np.asarray(train_indices))
        X_test = _subset(X, np.asarray(test_indices))
        y_train = targets[np.asarray(train_indices)]
        y_test = targets[np.asarray(test_indices)]
        try:
            estimator.fit(X_train, y_train)
            predicted = estimator.predict(X_test)
        except Exception as exc:
            raise ModelError(f"Cross-validation fold {fold_index} failed during fit/predict: {exc}") from exc
        estimators.append(estimator)
        predicted_array = np.asarray(predicted)
        predictions.append(predicted_array)
        for original_index, prediction in zip(np.asarray(test_indices), predicted_array):
            prediction_slots[int(original_index)] = prediction
        test_index_folds.append(np.asarray(test_indices))

        probabilities = None
        scores = None
        try:
            probabilities = np.asarray(estimator.predict_proba(X_test))
            class_orders.append(np.asarray(getattr(estimator, "classes_", np.arange(probabilities.shape[1]))))
        except (AttributeError, NotImplementedError):
            probabilities = None
            probability_unavailable = True
        except Exception as exc:
            probabilities = None
            probability_unavailable = True
            notices.append(f"Fold {fold_index}: predict_proba failed ({exc}); probability metrics are unavailable")
        if probabilities is None and task == "classification":
            try:
                scores = np.asarray(estimator.decision_function(X_test))
            except (AttributeError, NotImplementedError):
                scores = None
            except Exception as exc:
                notices.append(f"Fold {fold_index}: decision_function failed ({exc}); AUC metrics are unavailable")

        if task == "classification":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fold = compute_classification_metrics(
                    y_test,
                    predicted,
                    probabilities,
                    scores,
                    average="macro",
                    n_bootstrap=0,
                )
        else:
            try:
                fold = _regression_core(np.asarray(y_test, dtype=float), np.asarray(predicted, dtype=float))
            except (TypeError, ValueError) as exc:
                raise DataValidationError("Regression cross-validation requires finite numeric targets and predictions") from exc
            fold["warnings"] = []
        fold["fold"] = fold_index
        fold["train_size"] = int(len(train_indices))
        fold["test_size"] = int(len(test_indices))
        fold["train_indices"] = np.asarray(train_indices).tolist()
        fold["test_indices"] = np.asarray(test_indices).tolist()
        fold["scores"] = {}
        scorers, _ = _scorers(scoring, estimator)
        for score_name, scorer in scorers.items():
            try:
                score_value = float(scorer(estimator, X_test, y_test))
                fold["scores"][score_name] = score_value if np.isfinite(score_value) else None
            except (TypeError, ValueError, ArithmeticError) as exc:
                fold["scores"][score_name] = None
                notices.append(f"Fold {fold_index}: scorer '{score_name}' was undefined ({exc})")
        fold_metrics.append(fold)
        fold_scores.append(dict(fold["scores"]))
        if probabilities is not None:
            probability_folds.append(probabilities)

    global_labels = _ordered_labels(targets)
    aligned_probabilities = None
    if task == "classification" and probability_folds and len(probability_folds) == len(splits):
        expected_columns = 2 if len(global_labels) == 2 else len(global_labels)
        if all(
            probabilities.ndim == 2
            and probabilities.shape[1] == expected_columns
            for probabilities in probability_folds
        ):
            if all(np.array_equal(order, global_labels) for order in class_orders):
                concatenated = np.concatenate(probability_folds, axis=0)
                coverage = np.concatenate(test_index_folds)
                if len(np.unique(coverage)) == len(targets):
                    ordered_probabilities = np.empty((len(targets), expected_columns), dtype=float)
                    for indices, probabilities in zip(test_index_folds, probability_folds):
                        ordered_probabilities[indices] = probabilities
                    aligned_probabilities = ordered_probabilities
                else:
                    aligned_probabilities = concatenated
                    notices.append("Validation folds do not cover every sample exactly once; probabilities remain in fold order")
            else:
                notices.append("Fold-specific class orders differ; out-of-fold probabilities were not aligned or fabricated")
        else:
            notices.append("Fold probability shapes differ from the observed class set; out-of-fold probabilities are unavailable")
    if probability_unavailable and task == "classification":
        notices.append("At least one fold did not provide probabilities; probability-dependent metrics may be unavailable")

    scoring_names = list(fold_scores[0]) if fold_scores else []
    preferred = scoring_names[0] if scoring_names else None
    scoring_directions: dict[str, int] = {}
    if scoring is not None:
        _, scoring_directions = _scorers(scoring, estimators[0])
    direction = scoring_directions.get(preferred, 1)
    summary = summarize_cv_results(
        {"fold_metrics": fold_metrics},
        task=task,
        preferred=preferred,
        direction=direction,
    )
    out_of_fold_predictions = (
        np.asarray(prediction_slots)
        if predictions and all(value is not None for value in prediction_slots)
        else (np.concatenate(predictions) if predictions else np.asarray([]))
    )
    result: dict[str, Any] = {
        "task": task,
        "n_splits": n_splits,
        "cv": cv,
        "scoring_names": scoring_names,
        "fold_metrics": fold_metrics,
        "fold_results": fold_metrics,
        "fold_scores": fold_scores,
        "summary": summary,
        "mean": summary["mean"],
        "std": summary["std"],
        "mean_std": summary["mean_std"],
        "best_fold": summary["best_fold"],
        "best_fold_index": summary["best_fold"],
        "best_fold_metrics": fold_metrics[summary["best_fold"]] if summary["best_fold"] is not None else None,
        "predictions": out_of_fold_predictions,
        "probabilities": aligned_probabilities,
        "warnings": notices,
    }
    if return_estimator:
        result["estimators"] = estimators
    return result


def summarize_cv_results(
    results: Any,
    *,
    task: str = "classification",
    preferred: str | None = None,
    direction: int = 1,
) -> dict[str, Any]:
    """Summarize numeric fold metrics without treating nested arrays as scalars."""
    if isinstance(results, Mapping):
        folds = results.get("fold_metrics", results.get("folds", results.get("fold_results")))
    else:
        folds = results
    if not isinstance(folds, (list, tuple)) or not folds:
        raise DataValidationError("results must contain a non-empty list of fold metrics")
    normalized: list[dict[str, Any]] = []
    for fold in folds:
        if not isinstance(fold, Mapping):
            raise DataValidationError("Each fold result must be a mapping")
        payload = dict(fold)
        if "metrics" in payload and isinstance(payload["metrics"], Mapping):
            nested = dict(payload["metrics"])
            nested.update({key: value for key, value in payload.items() if key != "metrics"})
            payload = nested
        normalized.append(payload)
    names: set[str] = set()
    for fold in normalized:
        names.update(key for key, value in fold.items() if key not in {"fold", "scores", "warnings"} and _finite_number(value))
        names.update(
            f"score::{key}" for key, value in fold.get("scores", {}).items() if _finite_number(value)
        )
    mean: dict[str, float | None] = {}
    std: dict[str, float | None] = {}
    mean_std: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        values: list[float] = []
        for fold in normalized:
            if name.startswith("score::"):
                value = fold.get("scores", {}).get(name.split("::", 1)[1])
            else:
                value = fold.get(name)
            if _finite_number(value):
                values.append(float(value))
        if not values:
            continue
        array = np.asarray(values, dtype=float)
        mean[name] = float(np.mean(array))
        std[name] = float(np.std(array, ddof=0))
        mean_std[name] = {
            "mean": mean[name],
            "std": std[name],
            "min": float(np.min(array)),
            "max": float(np.max(array)),
            "n_folds": int(len(array)),
        }
    for name, values in list(mean_std.items()):
        if name.startswith("score::"):
            alias = name.split("::", 1)[1]
            if alias not in mean_std:
                mean[alias] = values["mean"]
                std[alias] = values["std"]
                mean_std[alias] = dict(values)
    if preferred and preferred in normalized[0].get("scores", {}):
        best_fold = _select_best_fold(normalized, task=task, preferred=preferred, direction=direction)
    else:
        best_fold = _select_best_fold(normalized, task=task)
    return {
        "n_folds": len(normalized),
        "mean": mean,
        "std": std,
        "mean_std": mean_std,
        "best_fold": best_fold,
        "best_fold_index": best_fold,
        "best_fold_metrics": normalized[best_fold] if best_fold is not None else None,
    }
