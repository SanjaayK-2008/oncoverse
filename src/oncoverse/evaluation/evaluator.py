from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import re

import numpy as np
import pandas as pd

from ..core.exceptions import DataValidationError, ModelError
from .metrics import _ordered_labels, compute_metrics
from ..utils.visualization import (
    plot_calibration_curve,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_distribution,
    plot_precision_recall_curve,
    plot_roc_curve,
)


__all__ = ["evaluate_predictions", "evaluate_model", "Evaluator"]


def _safe_prefix(prefix: str) -> str:
    if not isinstance(prefix, str):
        raise DataValidationError("prefix must be a string")
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix).strip("._")
    return sanitized or "evaluation"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")


def _add_plot(
    plot_paths: list[Path],
    notices: list[str],
    plot_function: Any,
    *args: Any,
    **kwargs: Any,
) -> None:
    try:
        path = plot_function(*args, **kwargs)
        if isinstance(path, list):
            plot_paths.extend(path)
        elif path is not None:
            plot_paths.append(Path(path))
    except Exception as exc:
        notices.append(f"Plot {plot_function.__name__} could not be generated: {exc}")


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    y_prob: Any = None,
    *,
    task: str = "classification",
    output_dir: Any = None,
    prefix: str = "evaluation",
    generate_plots: bool = True,
    threshold: float = 0.5,
    **metric_kwargs: Any,
) -> dict[str, Any]:
    """Evaluate predictions and optionally save a JSON summary and PNG figures.

    Provided class predictions are authoritative. ``threshold`` is recorded for
    binary probability interpretation; ``evaluate_model`` applies a non-default
    threshold when constructing predictions from probabilities.
    """
    if task not in {"classification", "regression"}:
        raise DataValidationError("task must be 'classification' or 'regression'")
    if task == "classification":
        metrics = compute_metrics(
            y_true,
            y_pred,
            y_prob,
            task=task,
            threshold=threshold,
            **metric_kwargs,
        )
    else:
        metrics = compute_metrics(y_true, y_pred, task=task, **metric_kwargs)
    result: dict[str, Any] = dict(metrics)
    result["metrics"] = dict(metrics)
    notices = list(metrics.get("warnings", []))
    plot_paths: list[Path] = []
    summary_path: Path | None = None
    directory: Path | None = None
    safe_prefix = _safe_prefix(prefix)
    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        summary_path = directory / f"{safe_prefix}_summary.json"
        if generate_plots:
            if task == "classification":
                _add_plot(
                    plot_paths,
                    notices,
                    plot_confusion_matrix,
                    y_true,
                    y_pred,
                    directory / f"{safe_prefix}_confusion_matrix.png",
                )
                if metrics.get("roc_auc") is not None:
                    score_values = y_prob if y_prob is not None else metric_kwargs.get("y_score")
                    _add_plot(
                        plot_paths,
                        notices,
                        plot_roc_curve,
                        y_true,
                        score_values,
                        directory / f"{safe_prefix}_roc_curve.png",
                    )
                if metrics.get("pr_auc") is not None:
                    score_values = y_prob if y_prob is not None else metric_kwargs.get("y_score")
                    _add_plot(
                        plot_paths,
                        notices,
                        plot_precision_recall_curve,
                        y_true,
                        score_values,
                        directory / f"{safe_prefix}_precision_recall_curve.png",
                    )
                if y_prob is not None and metrics.get("brier") is not None:
                    labels = _ordered_labels(np.asarray(y_true), np.asarray(y_pred))
                    if len(labels) == 2:
                        _add_plot(
                            plot_paths,
                            notices,
                            plot_calibration_curve,
                            y_true,
                            y_prob,
                            directory / f"{safe_prefix}_calibration_curve.png",
                        )
            else:
                truth = np.asarray(y_true)
                predictions = np.asarray(y_pred)
                _add_plot(
                    plot_paths,
                    notices,
                    plot_distribution,
                    np.column_stack((truth, predictions)),
                    directory / f"{safe_prefix}_prediction_distribution.png",
                    labels=["Observed", "Predicted"],
                    title="Observed and predicted values",
                )
                _add_plot(
                    plot_paths,
                    notices,
                    plot_distribution,
                    truth - predictions,
                    directory / f"{safe_prefix}_residuals.png",
                    title="Residual distribution (observed - predicted)",
                )
    elif generate_plots:
        notices.append("Plots were requested but output_dir was not supplied; no files were written")

    result["warnings"] = notices
    result["metrics"]["warnings"] = list(notices)
    result["summary_path"] = summary_path
    result["json_path"] = summary_path
    result["metrics_path"] = summary_path
    result["plot_paths"] = plot_paths
    result["paths"] = {"summary": summary_path, "plots": plot_paths}
    if summary_path is not None:
        _write_summary(summary_path, result)
    return result


def evaluate_model(
    model: Any,
    X: Any,
    y: Any,
    *,
    task: str = "classification",
    output_dir: Any = None,
    prefix: str = "evaluation",
    generate_plots: bool = True,
    threshold: float = 0.5,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run an already-fitted model and evaluate its predictions.

    Missing ``predict_proba`` support is not an error. Binary decision-function
    scores are used for AUC when probabilities are unavailable.
    """
    if task not in {"classification", "regression"}:
        raise DataValidationError("task must be 'classification' or 'regression'")
    notices: list[str] = []
    try:
        predictions = model.predict(X)
    except Exception as exc:
        raise ModelError(f"model.predict failed: {exc}") from exc
    probabilities = None
    scores = None
    if task == "classification":
        try:
            probabilities = model.predict_proba(X)
        except (AttributeError, NotImplementedError):
            notices.append("Model does not provide predict_proba; probability metrics are unavailable")
        except Exception as exc:
            notices.append(f"model.predict_proba failed ({exc}); continuing without probabilities")
        if probabilities is None:
            try:
                scores = model.decision_function(X)
            except (AttributeError, NotImplementedError):
                pass
            except Exception as exc:
                notices.append(f"model.decision_function failed ({exc}); score metrics are unavailable")
        else:
            probabilities = np.asarray(probabilities)
            model_classes = getattr(model, "classes_", None)
            if model_classes is not None and probabilities.ndim == 2:
                model_classes = np.asarray(model_classes)
                ordered_classes = _ordered_labels(np.asarray(y), np.asarray(predictions))
                if len(model_classes) == probabilities.shape[1] and set(map(str, model_classes)) == set(map(str, ordered_classes)):
                    column_order = [int(np.flatnonzero(model_classes == label)[0]) for label in ordered_classes]
                    probabilities = probabilities[:, column_order]
            try:
                threshold_value = float(threshold)
            except (TypeError, ValueError) as exc:
                raise DataValidationError("threshold must be a finite number between 0 and 1") from exc
            if not np.isfinite(threshold_value) or not 0.0 <= threshold_value <= 1.0:
                raise DataValidationError("threshold must be between 0 and 1")
            if probabilities.ndim == 1:
                probabilities = probabilities[:, None]
            if threshold_value != 0.5 and probabilities.ndim == 2 and probabilities.shape[1] in {1, 2}:
                classes = _ordered_labels(np.asarray(y), np.asarray(predictions))
                if len(classes) == 2:
                    positive_probability = probabilities[:, 0] if probabilities.shape[1] == 1 else probabilities[:, 1]
                    predictions = classes[(positive_probability >= threshold_value).astype(int)]
    kwargs.pop("y_prob", None)
    kwargs.pop("y_score", None)
    if scores is not None:
        kwargs["y_score"] = scores
    result = evaluate_predictions(
        y,
        predictions,
        probabilities,
        task=task,
        output_dir=output_dir,
        prefix=prefix,
        generate_plots=generate_plots,
        threshold=threshold,
        **kwargs,
    )
    result["warnings"] = list(result.get("warnings", [])) + notices
    result["metrics"]["warnings"] = list(result["warnings"])
    if result.get("summary_path") is not None:
        _write_summary(Path(result["summary_path"]), result)
    return result


class Evaluator:
    """Configured wrapper around prediction and fitted-model evaluation."""

    def __init__(
        self,
        *,
        output_dir: Any = None,
        prefix: str = "evaluation",
        generate_plots: bool = True,
        threshold: float = 0.5,
        **metric_kwargs: Any,
    ) -> None:
        self.output_dir = output_dir
        self.prefix = prefix
        self.generate_plots = bool(generate_plots)
        self.threshold = threshold
        self.metric_kwargs = dict(metric_kwargs)

    def evaluate_predictions(
        self,
        y_true: Any,
        y_pred: Any,
        y_prob: Any = None,
        *,
        task: str = "classification",
        **overrides: Any,
    ) -> dict[str, Any]:
        options = {
            "output_dir": self.output_dir,
            "prefix": self.prefix,
            "generate_plots": self.generate_plots,
            "threshold": self.threshold,
            **self.metric_kwargs,
            **overrides,
        }
        return evaluate_predictions(y_true, y_pred, y_prob, task=task, **options)

    def evaluate_model(
        self,
        model: Any,
        X: Any,
        y: Any,
        *,
        task: str = "classification",
        **overrides: Any,
    ) -> dict[str, Any]:
        options = {
            "output_dir": self.output_dir,
            "prefix": self.prefix,
            "generate_plots": self.generate_plots,
            "threshold": self.threshold,
            **self.metric_kwargs,
            **overrides,
        }
        return evaluate_model(model, X, y, task=task, **options)

    def evaluate(self, model: Any, X: Any, y: Any, **kwargs: Any) -> dict[str, Any]:
        return self.evaluate_model(model, X, y, **kwargs)
