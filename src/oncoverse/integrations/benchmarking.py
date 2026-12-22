from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real
import time
from typing import Any

import numpy as np

from .conversion import validate_xy
from .lazy import require


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _task(value: str) -> str:
    if not isinstance(value, str) or value.lower() not in {"classification", "regression"}:
        raise ValueError("task must be 'classification' or 'regression'")
    return value.lower()


def _split(X: Any, y: Any, test_size: float | int, task: str, seed: int):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(test_size, (bool, np.bool_)) or not isinstance(test_size, (Integral, Real)):
        raise ValueError("test_size must be a fraction or integer sample count")
    if isinstance(test_size, Integral):
        if not 0 < int(test_size):
            raise ValueError("test_size count must be positive")
    elif not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size fraction must lie between zero and one")
    features, targets = validate_xy(X, y)
    if features.shape[0] < 2:
        raise ValueError("at least two observations are required")
    sklearn = require("scikit-learn")
    test_count = int(test_size) if isinstance(test_size, Integral) else int(np.ceil(features.shape[0] * test_size))
    if test_count >= features.shape[0]:
        raise ValueError("test_size must leave at least one training sample")
    if task == "regression" and test_count < 2:
        raise ValueError("regression benchmarking requires at least two test samples")
    stratify = None
    if task == "classification":
        classes, counts = np.unique(targets, return_counts=True)
        if (
            len(classes) > 1
            and counts.min() >= 2
            and test_count >= len(classes)
            and features.shape[0] - test_count >= len(classes)
        ):
            stratify = targets
    split = sklearn.model_selection.train_test_split(
        features,
        targets,
        test_size=test_size,
        random_state=int(seed),
        stratify=stratify,
    )
    return (*split, sklearn)


def _metrics(sklearn: Any, task: str, y_test: Any, predictions: Any) -> dict[str, Any]:
    metrics = sklearn.metrics
    if task == "regression":
        return {
            "mean_squared_error": float(metrics.mean_squared_error(y_test, predictions)),
            "mean_absolute_error": float(metrics.mean_absolute_error(y_test, predictions)),
            "r2": float(metrics.r2_score(y_test, predictions)),
        }
    result: dict[str, Any] = {
        "accuracy": float(metrics.accuracy_score(y_test, predictions)),
        "precision": float(metrics.precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall": float(metrics.recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1": float(metrics.f1_score(y_test, predictions, average="weighted", zero_division=0)),
    }
    return result


def _probability_metrics(sklearn: Any, y_test: Any, probabilities: Any, classes: Any) -> dict[str, Any]:
    metrics = sklearn.metrics
    values = np.asarray(probabilities)
    result: dict[str, Any] = {}
    if len(classes) < 2:
        return result
    try:
        if len(classes) == 2 and values.ndim == 2 and values.shape[1] == 2:
            result["roc_auc"] = float(metrics.roc_auc_score(y_test, values[:, 1]))
        elif len(classes) > 2 and values.ndim == 2 and values.shape[1] == len(classes):
            result["roc_auc"] = float(
                metrics.roc_auc_score(y_test, values, multi_class="ovr", average="weighted", labels=classes)
            )
    except ValueError:
        pass
    try:
        result["log_loss"] = float(metrics.log_loss(y_test, values, labels=classes))
    except ValueError:
        pass
    return result


def benchmark_estimators(
    estimators: Mapping[str, Any],
    X: Any,
    y: Any,
    test_size: float | int = 0.2,
    task: str = "classification",
    seed: int = 42,
    *,
    repeats: int = 1,
) -> dict[str, dict[str, Any]]:
    """Fit cloned estimators and report holdout timings and sklearn metrics."""
    selected_task = _task(task)
    if not isinstance(estimators, Mapping) or not estimators:
        raise ValueError("estimators must be a non-empty mapping")
    if any(not isinstance(name, str) or not name for name in estimators):
        raise ValueError("estimator names must be non-empty strings")
    repeat_count = _positive_integer(repeats, "repeats")
    X_train, X_test, y_train, y_test, sklearn = _split(X, y, test_size, selected_task, seed)
    results: dict[str, dict[str, Any]] = {}
    for name, supplied in estimators.items():
        prototype = supplied() if callable(supplied) and not hasattr(supplied, "fit") else supplied
        estimator = sklearn.base.clone(prototype)
        if "random_state" in estimator.get_params(deep=False):
            estimator.set_params(random_state=int(seed))
        fit_times: list[float] = []
        predict_times: list[float] = []
        for _ in range(repeat_count):
            estimator = sklearn.base.clone(estimator)
            started = time.perf_counter()
            estimator.fit(X_train, y_train)
            fit_times.append(time.perf_counter() - started)
            started = time.perf_counter()
            predictions = estimator.predict(X_test)
            predict_times.append(time.perf_counter() - started)
        values: dict[str, Any] = {
            "fit_seconds": float(np.mean(fit_times)),
            "predict_seconds": float(np.mean(predict_times)),
            **_metrics(sklearn, selected_task, y_test, predictions),
        }
        if selected_task == "classification" and callable(getattr(estimator, "predict_proba", None)):
            values.update(
                _probability_metrics(sklearn, y_test, estimator.predict_proba(X_test), estimator.classes_)
            )
        results[name] = values
    return results


def benchmark_neural_model(
    adapter: Any,
    X: Any,
    y: Any,
    test_size: float | int = 0.2,
    task: str = "classification",
    seed: int = 42,
    *,
    fit_kwargs: Mapping[str, Any] | None = None,
    predict_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a model adapter and report holdout timings and metrics."""
    if not callable(getattr(adapter, "fit", None)) or not callable(getattr(adapter, "predict", None)):
        raise TypeError("adapter must provide fit and predict")
    if fit_kwargs is not None and not isinstance(fit_kwargs, Mapping):
        raise TypeError("fit_kwargs must be a mapping or None")
    if predict_kwargs is not None and not isinstance(predict_kwargs, Mapping):
        raise TypeError("predict_kwargs must be a mapping or None")
    selected_task = _task(task)
    X_train, X_test, y_train, y_test, sklearn = _split(X, y, test_size, selected_task, seed)
    started = time.perf_counter()
    adapter.fit(X_train, y_train, **dict(fit_kwargs or {}))
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    predictions = adapter.predict(X_test, **dict(predict_kwargs or {}))
    predict_seconds = time.perf_counter() - started
    result: dict[str, Any] = {
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
        **_metrics(sklearn, selected_task, y_test, predictions),
    }
    if selected_task == "classification" and callable(getattr(adapter, "predict_proba", None)):
        probabilities = adapter.predict_proba(X_test, **dict(predict_kwargs or {}))
        if probabilities is not None:
            result.update(_probability_metrics(sklearn, y_test, probabilities, np.unique(y_train)))
    return result


__all__ = ["benchmark_estimators", "benchmark_neural_model"]
