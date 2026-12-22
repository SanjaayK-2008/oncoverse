from __future__ import annotations

from numbers import Real
from typing import Any

import numpy as np

from .conversion import feature_matrix
from .lazy import import_api, require


def _survival_arrays(event: Any, time: Any) -> tuple[np.ndarray, np.ndarray]:
    try:
        events = np.asarray(event)
    except (TypeError, ValueError) as exc:
        raise ValueError("event must be a regular one-dimensional array") from exc
    durations = feature_matrix(time, name="time", ndim=1)
    if events.ndim != 1 or events.shape != durations.shape:
        raise ValueError("event and time must be aligned one-dimensional arrays")
    if events.dtype.kind not in "biuf" or not np.isin(events, [0, 1]).all():
        raise ValueError("event must contain boolean or 0/1 indicators")
    if np.any(durations < 0):
        raise ValueError("time must contain non-negative durations")
    return events.astype(bool), durations.astype(float, copy=False)


def make_survival_target(event: Any, time: Any) -> np.ndarray:
    """Create a scikit-survival structured target with boolean event and float64 time."""
    events, durations = _survival_arrays(event, time)
    target = np.empty(durations.shape[0], dtype=[("event", np.bool_), ("time", np.float64)])
    target["event"] = events
    target["time"] = durations
    return target


def _structured_target(values: Any, name: str, n_rows: int | None = None) -> np.ndarray:
    try:
        target = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a structured survival array") from exc
    if target.ndim != 1 or target.dtype.names is None or not {"event", "time"}.issubset(target.dtype.names):
        raise ValueError(f"{name} must be a structured array with event and time fields")
    if n_rows is not None and target.shape[0] != n_rows:
        raise ValueError(f"{name} rows must align with event and time")
    return make_survival_target(target["event"], target["time"])


def fit_kaplan_meier(durations: Any, event_observed: Any) -> Any:
    """Fit and return a lifelines Kaplan-Meier estimator."""
    fitter_class = import_api("lifelines", "KaplanMeierFitter")
    events, times = _survival_arrays(event_observed, durations)
    return fitter_class().fit(times, events)


def compare_survival_groups(
    durations_a: Any,
    durations_b: Any,
    event_a: Any,
    event_b: Any,
    **kwargs: Any,
) -> Any:
    """Compare two survival groups with lifelines' log-rank test."""
    test = import_api("lifelines", "statistics.logrank_test")
    events_a, times_a = _survival_arrays(event_a, durations_a)
    events_b, times_b = _survival_arrays(event_b, durations_b)
    return test(times_a, times_b, events_a, events_b, **kwargs)


def fit_cox_lifelines(
    frame: Any,
    duration_col: str,
    event_col: str,
    *,
    penalizer: float = 0.0,
) -> Any:
    """Fit and return a lifelines Cox proportional-hazards model."""
    fitter_class = import_api("lifelines", "CoxPHFitter")
    if not hasattr(frame, "columns") or not hasattr(frame, "__getitem__"):
        raise TypeError("frame must be a pandas-style table with named columns")
    columns = list(frame.columns)
    if duration_col not in columns or event_col not in columns:
        raise ValueError("frame must contain the configured duration and event columns")
    if duration_col == event_col:
        raise ValueError("duration_col and event_col must differ")
    if isinstance(penalizer, (bool, np.bool_)) or not isinstance(penalizer, Real):
        raise ValueError("penalizer must be a finite non-negative number")
    if not np.isfinite(penalizer) or penalizer < 0:
        raise ValueError("penalizer must be a finite non-negative number")
    _survival_arrays(frame[event_col], frame[duration_col])
    return fitter_class(penalizer=float(penalizer)).fit(
        frame, duration_col=duration_col, event_col=event_col
    )


def fit_survival_estimator(
    backend: str,
    X: Any,
    time: Any,
    event: Any,
    *,
    random_state: int = 42,
    **kwargs: Any,
) -> Any:
    """Fit a scikit-survival Cox model or random survival forest."""
    if not isinstance(backend, str) or backend.lower() not in {"cox", "rsf"}:
        raise ValueError("backend must be 'cox' or 'rsf'")
    require("scikit-survival")
    values = feature_matrix(X, name="X", ndim=2)
    target = make_survival_target(event, time)
    if target.shape[0] != values.shape[0]:
        raise ValueError("X rows must align with event and time")
    if backend.lower() == "cox":
        estimator = import_api("scikit-survival", "linear_model.CoxPHSurvivalAnalysis")(**kwargs)
    else:
        params = dict(kwargs)
        params.setdefault("n_estimators", 100)
        params.setdefault("random_state", random_state)
        estimator = import_api("scikit-survival", "ensemble.RandomSurvivalForest")(**params)
    return estimator.fit(values, target)


def survival_metrics(
    event: Any,
    time: Any,
    risk: Any,
    survival_train: Any = None,
    survival_test: Any = None,
    times: Any = None,
) -> dict[str, Any]:
    """Compute censored concordance and optional cumulative dynamic AUC."""
    require("scikit-survival")
    events, durations = _survival_arrays(event, time)
    risk_values = feature_matrix(risk, name="risk", ndim=1)
    if risk_values.shape != durations.shape:
        raise ValueError("risk must align with event and time")
    concordance = import_api("scikit-survival", "metrics.concordance_index_censored")
    index, concordant, discordant, tied_risk, tied_time = concordance(events, durations, risk_values)
    result: dict[str, Any] = {
        "concordance_index": float(index),
        "concordant_pairs": int(concordant),
        "discordant_pairs": int(discordant),
        "tied_risk_pairs": int(tied_risk),
        "tied_time_pairs": int(tied_time),
        "cumulative_dynamic_auc": None,
    }
    if survival_train is None and survival_test is None and times is None:
        return result
    if survival_train is None or survival_test is None:
        raise ValueError("survival_train and survival_test must be supplied together")
    if times is None:
        return result
    training_target = _structured_target(survival_train, "survival_train")
    test_target = _structured_target(survival_test, "survival_test", durations.shape[0])
    if not np.array_equal(test_target["event"], events) or not np.array_equal(
        test_target["time"], durations
    ):
        raise ValueError("survival_test must match event and time")
    evaluation_times = feature_matrix(times, name="times", ndim=1)
    if (
        np.any(evaluation_times <= 0)
        or np.any(evaluation_times > durations.max())
        or np.any(np.diff(evaluation_times) <= 0)
    ):
        raise ValueError("times must be strictly increasing, positive, and within observed follow-up")
    cumulative_auc = import_api("scikit-survival", "metrics.cumulative_dynamic_auc")
    auc_values, mean_auc = cumulative_auc(
        training_target, test_target, risk_values, evaluation_times
    )
    result["cumulative_dynamic_auc"] = {
        "times": evaluation_times,
        "auc": np.asarray(auc_values),
        "mean_auc": float(mean_auc),
    }
    return result


__all__ = [
    "compare_survival_groups", "fit_cox_lifelines", "fit_kaplan_meier",
    "fit_survival_estimator", "make_survival_target", "survival_metrics",
]
