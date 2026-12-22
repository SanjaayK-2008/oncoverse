from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
import warnings

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

from ..core.exceptions import DataValidationError


__all__ = [
    "plot_class_distribution",
    "plot_missing_values",
    "plot_distribution",
    "plot_correlation_heatmap",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_precision_recall_curve",
    "plot_calibration_curve",
    "plot_training_history",
    "plot_feature_importance",
    "plot_model_comparison",
    "plot_embedding",
]


_ACCESSIBLE_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442")


def _output_path(output_path: Any) -> Path:
    if output_path is None:
        raise DataValidationError("output_path must be supplied")
    path = Path(output_path)
    if path.exists() and path.is_dir():
        raise DataValidationError("output_path must name a file, not a directory")
    return path


@contextmanager
def _figure(output_path: Path, *, nrows: int = 1, ncols: int = 1, figsize: tuple[float, float] | None = None) -> Iterator[tuple[Any, Any]]:
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    try:
        yield fig, axes
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def _as_dataframe(data: Any, *, name: str = "data") -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, pd.Series):
        frame = data.to_frame()
    else:
        try:
            array = np.asarray(data)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"{name} must be a DataFrame or a regular array") from exc
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            raise DataValidationError(f"{name} must be one- or two-dimensional")
        frame = pd.DataFrame(array)
    if frame.shape[0] == 0:
        raise DataValidationError(f"{name} must contain at least one row")
    return frame


def _numeric_matrix(data: Any, *, name: str = "data") -> np.ndarray:
    frame = _as_dataframe(data, name=name)
    try:
        matrix = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        numeric = frame.select_dtypes(include=np.number)
        if numeric.shape[1] == 0:
            raise DataValidationError(f"{name} must contain numeric values") from exc
        matrix = numeric.to_numpy(dtype=np.float64)
    if matrix.shape[1] == 0:
        raise DataValidationError(f"{name} must contain at least one column")
    return matrix


def _finite_vector(values: Any, *, name: str) -> np.ndarray:
    if values is None:
        raise DataValidationError(f"{name} must not be None")
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    try:
        vector = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must be a regular array") from exc
    if vector.ndim == 2 and vector.shape[1] == 1:
        vector = vector[:, 0]
    if vector.ndim != 1 or vector.size == 0:
        raise DataValidationError(f"{name} must be a non-empty one-dimensional array")
    if np.asarray(pd.isna(vector)).any():
        raise DataValidationError(f"{name} must not contain missing values")
    if np.issubdtype(vector.dtype, np.number) and np.isinf(vector).any():
        raise DataValidationError(f"{name} must not contain infinite values")
    return vector


def _curve_scores(y_true: Any, y_score: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    truth = _finite_vector(y_true, name="y_true")
    labels = np.unique(truth)
    try:
        scores = np.asarray(y_score, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("y_score must contain numeric scores or probabilities") from exc
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.ndim != 2 or scores.shape[0] != len(truth) or scores.shape[1] == 0:
        raise DataValidationError("y_score must have one row per target and at least one column")
    if not np.isfinite(scores).all():
        raise DataValidationError("y_score must contain only finite values")
    if len(labels) == 2:
        if scores.shape[1] == 1:
            positive = scores[:, 0]
        elif scores.shape[1] == 2:
            positive = scores[:, 1]
        else:
            raise DataValidationError("Binary y_score must have one or two columns")
        return truth, positive, labels, "binary"
    if len(labels) > 2:
        if scores.shape[1] != len(labels):
            raise DataValidationError("Multiclass curves require one probability column per class")
        if np.any(scores < 0.0) or np.any(scores > 1.0) or not np.allclose(scores.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
            raise DataValidationError("Multiclass curves require a valid probability matrix whose rows sum to one")
        return truth, scores, labels, "multiclass"
    raise DataValidationError("ROC and precision-recall curves require at least two target classes")


def plot_class_distribution(
    y: Any,
    output_path: Any,
    *,
    title: str = "Class distribution",
    color: str = _ACCESSIBLE_COLORS[0],
    normalize: bool = False,
) -> Path:
    """Plot class counts (including a missing-value category) to a PNG."""
    path = _output_path(output_path)
    if y is None:
        raise DataValidationError("y must not be None")
    if hasattr(y, "detach"):
        y = y.detach().cpu().numpy()
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise DataValidationError("Class distribution requires a one-dimensional target or single-column DataFrame")
        y = y.iloc[:, 0]
    try:
        values = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("y must be a regular one-dimensional target") from exc
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.size == 0:
        raise DataValidationError("y must be a non-empty one-dimensional target")
    if np.issubdtype(values.dtype, np.number) and np.isinf(values).any():
        raise DataValidationError("y must not contain infinite values")
    series = pd.Series(values).fillna("Missing")
    counts = series.value_counts(dropna=False)
    try:
        counts = counts.sort_index()
    except TypeError:
        counts = counts.sort_values(ascending=False)
    heights = counts.to_numpy(dtype=float)
    if normalize:
        heights = heights / heights.sum() * 100.0
    with _figure(path, figsize=(max(6.0, len(counts) * 0.8), 4.5)) as (fig, ax):
        bars = ax.bar([str(value) for value in counts.index], heights, color=color)
        ax.set_title(title)
        ax.set_ylabel("Percentage" if normalize else "Count")
        ax.set_xlabel("Class")
        ax.tick_params(axis="x", rotation=45)
        for bar, value in zip(bars, heights):
            label = f"{value:.1f}%" if normalize else f"{int(value)}"
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), label, ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
    return path


def plot_missing_values(
    data: Any,
    output_path: Any,
    *,
    title: str = "Missing values by feature",
    max_columns: int | None = 40,
    color: str = _ACCESSIBLE_COLORS[1],
) -> Path:
    """Plot missing-value counts and percentages for DataFrame or array input."""
    path = _output_path(output_path)
    frame = _as_dataframe(data)
    counts = frame.isna().sum().astype(int)
    if max_columns is not None:
        if isinstance(max_columns, bool) or not isinstance(max_columns, int) or max_columns < 1:
            raise DataValidationError("max_columns must be a positive integer or None")
        counts = counts.sort_values(ascending=False).iloc[:max_columns]
    percentages = counts.to_numpy(dtype=float) / len(frame) * 100.0
    figure_height = max(4.5, 0.32 * len(counts) + 1.8)
    with _figure(path, figsize=(8.0, figure_height)) as (fig, ax):
        positions = np.arange(len(counts))
        bars = ax.barh(positions, counts.to_numpy(), color=color)
        ax.set_yticks(positions, [str(column) for column in counts.index])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Missing count")
        for bar, count, percentage in zip(bars, counts.to_numpy(), percentages):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2.0, f" {int(count)} ({percentage:.1f}%)", va="center", fontsize=9)
        ax.set_xlim(0, max(1.0, float(counts.max()) * 1.25))
        fig.tight_layout()
    return path


def plot_distribution(
    data: Any,
    output_path: Any,
    *,
    column: str | Sequence[str] | None = None,
    bins: int = 30,
    title: str = "Feature distribution",
    labels: Sequence[str] | None = None,
    density: bool = False,
) -> Path:
    """Overlay numeric feature histograms for an array or DataFrame."""
    path = _output_path(output_path)
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise DataValidationError("bins must be a positive integer")
    if isinstance(data, pd.DataFrame):
        frame = data
        if column is not None:
            selected = [column] if isinstance(column, str) else list(column)
            missing = [name for name in selected if name not in frame.columns]
            if missing:
                raise DataValidationError(f"Columns not found: {missing}")
            frame = frame[selected]
        else:
            frame = frame.select_dtypes(include=np.number)
        names = [str(name) for name in frame.columns]
        columns = [frame[name].to_numpy(dtype=float) for name in frame.columns]
    else:
        matrix = _numeric_matrix(data)
        names = [f"Feature {index + 1}" for index in range(matrix.shape[1])]
        columns = [matrix[:, index] for index in range(matrix.shape[1])]
    if not columns:
        raise DataValidationError("No numeric columns are available to plot")
    if labels is None:
        display_labels = names
    else:
        display_labels = [str(label) for label in labels]
        if len(display_labels) != len(columns):
            raise DataValidationError("labels must contain one label per plotted column")
    with _figure(path, figsize=(8.0, 5.0)) as (fig, ax):
        for index, (values, label) in enumerate(zip(columns, display_labels)):
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                warnings.warn(f"Column '{label}' has no finite values and was skipped", RuntimeWarning)
                continue
            ax.hist(
                finite,
                bins=bins,
                density=density,
                alpha=0.6 if len(columns) > 1 else 0.85,
                color=_ACCESSIBLE_COLORS[index % len(_ACCESSIBLE_COLORS)],
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("Value")
        ax.set_ylabel("Density" if density else "Count")
        if len(columns) > 1:
            ax.legend()
        fig.tight_layout()
    return path


def plot_correlation_heatmap(
    data: Any,
    output_path: Any,
    *,
    method: str = "pearson",
    annot: bool = True,
    title: str = "Feature correlation",
    max_features: int | None = 50,
) -> Path:
    """Plot a numeric correlation matrix with NaN correlations masked."""
    path = _output_path(output_path)
    frame = _as_dataframe(data)
    numeric = frame.select_dtypes(include=np.number)
    if numeric.shape[1] == 0:
        raise DataValidationError("Correlation heatmap requires numeric columns")
    if max_features is not None:
        if isinstance(max_features, bool) or not isinstance(max_features, int) or max_features < 1:
            raise DataValidationError("max_features must be a positive integer or None")
        numeric = numeric.iloc[:, :max_features]
    if len(numeric) < 2:
        raise DataValidationError("Correlation heatmap requires at least two rows")
    correlation = numeric.corr(method=method)
    size = max(6.0, min(18.0, 0.55 * len(correlation) + 3.0))
    with _figure(path, figsize=(size, size)) as (fig, ax):
        image = ax.imshow(correlation.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        ax.set_xticks(np.arange(len(correlation)), [str(name) for name in correlation.columns], rotation=45, ha="right")
        ax.set_yticks(np.arange(len(correlation)), [str(name) for name in correlation.index])
        ax.set_title(title)
        if annot and len(correlation) <= 25:
            for row in range(len(correlation)):
                for column in range(len(correlation)):
                    value = correlation.iloc[row, column]
                    if np.isfinite(value):
                        ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8, color="black")
        fig.colorbar(image, ax=ax, label=f"{method} correlation", shrink=0.8)
        fig.tight_layout()
    return path


def plot_confusion_matrix(
    y_true: Any,
    y_pred: Any,
    output_path: Any,
    *,
    labels: Sequence[Any] | None = None,
    normalize: str | None = None,
    title: str = "Confusion matrix",
    cmap: str = "Blues",
) -> Path:
    """Plot a labeled confusion matrix with annotated cell values."""
    path = _output_path(output_path)
    truth = _finite_vector(y_true, name="y_true")
    predictions = _finite_vector(y_pred, name="y_pred")
    if len(truth) != len(predictions):
        raise DataValidationError("y_true and y_pred must have equal lengths")
    if labels is None:
        from sklearn.utils.multiclass import unique_labels
        ordered = unique_labels(truth, predictions)
    else:
        ordered = np.asarray(labels)
        if ordered.ndim != 1 or ordered.size == 0:
            raise DataValidationError("labels must be a non-empty vector")
    if normalize not in {None, "true", "pred", "all"}:
        raise DataValidationError("normalize must be None, 'true', 'pred', or 'all'")
    from sklearn.metrics import confusion_matrix
    matrix = confusion_matrix(truth, predictions, labels=ordered, normalize=normalize)
    size = max(5.0, min(12.0, 0.7 * len(ordered) + 3.5))
    with _figure(path, figsize=(size, size)) as (fig, ax):
        image = ax.imshow(matrix, cmap=cmap)
        ax.set_xticks(np.arange(len(ordered)), [str(label) for label in ordered], rotation=45, ha="right")
        ax.set_yticks(np.arange(len(ordered)), [str(label) for label in ordered])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(title)
        threshold = (np.nanmax(matrix) + np.nanmin(matrix)) / 2.0 if matrix.size else 0.0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                text = f"{value:.2f}" if normalize else f"{int(value)}"
                ax.text(column, row, text, ha="center", va="center", color="white" if value > threshold else "black")
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.tight_layout()
    return path


def plot_roc_curve(y_true: Any, y_score: Any, output_path: Any, *, title: str = "ROC curve") -> Path:
    """Plot binary ROC or multiclass one-vs-rest probability ROC curves."""
    path = _output_path(output_path)
    truth, scores, labels, kind = _curve_scores(y_true, y_score)
    with _figure(path, figsize=(6.8, 5.8)) as (fig, ax):
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#666666", label="Chance")
        if kind == "binary":
            binary_truth = (truth == labels[1]).astype(int)
            false_positive, true_positive, _ = roc_curve(binary_truth, scores)
            auc = roc_auc_score(binary_truth, scores)
            ax.plot(false_positive, true_positive, color=_ACCESSIBLE_COLORS[0], linewidth=2.2, label=f"Positive class '{labels[1]}' (AUC={auc:.3f})")
        else:
            one_hot = label_binarize(truth, classes=labels)
            for index, label in enumerate(labels):
                false_positive, true_positive, _ = roc_curve(one_hot[:, index], scores[:, index])
                auc = roc_auc_score(one_hot[:, index], scores[:, index])
                ax.plot(
                    false_positive,
                    true_positive,
                    color=_ACCESSIBLE_COLORS[index % len(_ACCESSIBLE_COLORS)],
                    linewidth=1.8,
                    label=f"Class '{label}' (AUC={auc:.3f})",
                )
        ax.set_title(title)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout()
    return path


def plot_precision_recall_curve(
    y_true: Any,
    y_score: Any,
    output_path: Any,
    *,
    title: str = "Precision-recall curve",
) -> Path:
    """Plot binary precision-recall or multiclass one-vs-rest curves."""
    path = _output_path(output_path)
    truth, scores, labels, kind = _curve_scores(y_true, y_score)
    with _figure(path, figsize=(6.8, 5.8)) as (fig, ax):
        if kind == "binary":
            binary_truth = (truth == labels[1]).astype(int)
            precision, recall, _ = precision_recall_curve(binary_truth, scores)
            average_precision = average_precision_score(binary_truth, scores)
            prevalence = float(np.mean(binary_truth))
            ax.plot([0.0, 1.0], [prevalence, prevalence], linestyle="--", color="#666666", label=f"Chance (AP={prevalence:.3f})")
            ax.plot(recall, precision, color=_ACCESSIBLE_COLORS[1], linewidth=2.2, label=f"Positive class '{labels[1]}' (AP={average_precision:.3f})")
        else:
            one_hot = label_binarize(truth, classes=labels)
            for index, label in enumerate(labels):
                precision, recall, _ = precision_recall_curve(one_hot[:, index], scores[:, index])
                average_precision = average_precision_score(one_hot[:, index], scores[:, index])
                ax.plot(
                    recall,
                    precision,
                    color=_ACCESSIBLE_COLORS[index % len(_ACCESSIBLE_COLORS)],
                    linewidth=1.8,
                    label=f"Class '{label}' (AP={average_precision:.3f})",
                )
        ax.set_title(title)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
    return path


def plot_calibration_curve(
    y_true: Any,
    y_prob: Any,
    output_path: Any,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
    title: str = "Calibration curve",
) -> Path:
    """Plot binary or multiclass top-label reliability with ECE annotation."""
    from ..evaluation.calibration import calibration_curve_data

    path = _output_path(output_path)
    curve = calibration_curve_data(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    if curve["warnings"]:
        raise DataValidationError("; ".join(curve["warnings"]))
    predicted = np.asarray(curve["mean_predicted_value"], dtype=float)
    observed = np.asarray(curve["fraction_of_positives"], dtype=float)
    counts = np.asarray(curve["bin_counts"], dtype=float)
    ece = float(np.sum(counts / counts.sum() * np.abs(observed - predicted))) if counts.sum() else np.nan
    with _figure(path, figsize=(6.8, 5.8)) as (fig, ax):
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#666666", label="Perfect calibration")
        ax.plot(predicted, observed, color=_ACCESSIBLE_COLORS[2], marker="o", linewidth=2.0, label="Observed calibration")
        ax.set_title(f"{title}\nECE={ece:.3f}" if np.isfinite(ece) else title)
        ax.set_xlabel("Mean predicted value" if curve["kind"] == "binary" else "Predicted confidence")
        ax.set_ylabel("Fraction of positives" if curve["kind"] == "binary" else "Fraction correct")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc="best")
        fig.tight_layout()
    return path


def plot_training_history(
    history: Any,
    output_path: Any,
    *,
    metrics: Sequence[str] | None = None,
    title: str = "Training history",
) -> Path:
    """Plot numeric entries from a mapping, DataFrame, or Keras-like history."""
    path = _output_path(output_path)
    if hasattr(history, "history"):
        history = history.history
    if isinstance(history, pd.DataFrame):
        frame = history
    elif isinstance(history, Mapping):
        frame = pd.DataFrame({str(key): value for key, value in history.items() if np.ndim(value) > 0})
    else:
        raise DataValidationError("history must be a mapping, DataFrame, or object with a history attribute")
    if metrics is not None:
        requested = list(metrics)
        missing = [name for name in requested if name not in frame.columns]
        if missing:
            raise DataValidationError(f"History metrics not found: {missing}")
        frame = frame[requested]
    frame = frame.select_dtypes(include=np.number)
    if frame.shape[1] == 0 or len(frame) == 0:
        raise DataValidationError("Training history has no numeric metric sequences")
    figure_height = max(4.5, min(12.0, 2.2 * frame.shape[1]))
    with _figure(path, nrows=frame.shape[1], ncols=1, figsize=(8.0, figure_height)) as (fig, axes):
        axes = np.atleast_1d(axes)
        for index, name in enumerate(frame.columns):
            values = frame[name].to_numpy(dtype=float)
            axes[index].plot(np.arange(1, len(values) + 1), values, color=_ACCESSIBLE_COLORS[index % len(_ACCESSIBLE_COLORS)], linewidth=1.8)
            axes[index].set_ylabel(str(name))
            axes[index].set_xlabel("Epoch")
            axes[index].grid(alpha=0.2)
        axes[0].set_title(title)
        fig.tight_layout()
    return path


def _importance_values(importances: Any) -> tuple[np.ndarray, list[str]]:
    if isinstance(importances, pd.DataFrame):
        if "importance" in importances.columns:
            frame = importances[["importance"]]
        elif importances.shape[1] == 1:
            frame = importances
        else:
            numeric = importances.select_dtypes(include=np.number)
            if numeric.shape[1] != 1:
                raise DataValidationError("Feature-importance DataFrame must contain one numeric importance column")
            frame = numeric
        names = [str(index) for index in frame.index]
        values = frame.iloc[:, 0].to_numpy(dtype=float)
    elif isinstance(importances, pd.Series):
        names = [str(index) for index in importances.index]
        values = importances.to_numpy(dtype=float)
    elif isinstance(importances, Mapping):
        names = [str(key) for key in importances]
        values = np.asarray(list(importances.values()), dtype=float)
    elif hasattr(importances, "feature_importances_"):
        names = [str(index) for index in range(len(importances.feature_importances_))]
        values = np.asarray(importances.feature_importances_, dtype=float)
    elif hasattr(importances, "coef_"):
        coefficients = np.asarray(importances.coef_, dtype=float)
        values = np.mean(np.abs(coefficients), axis=0) if coefficients.ndim > 1 else np.abs(coefficients)
        names = [str(index) for index in range(len(values))]
    else:
        try:
            values = np.asarray(importances, dtype=float)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("importances must be numeric values, a Series, DataFrame, or mapping") from exc
        if values.ndim == 2:
            values = np.mean(np.abs(values), axis=0)
        if values.ndim != 1:
            raise DataValidationError("importances must resolve to a one-dimensional vector")
        values = np.abs(values)
        names = [str(index) for index in range(len(values))]
    if values.ndim != 1 or values.size == 0:
        raise DataValidationError("importances must resolve to a non-empty vector")
    return values, names


def plot_feature_importance(
    importances: Any,
    output_path: Any,
    *,
    feature_names: Sequence[str] | None = None,
    max_features: int = 30,
    title: str = "Feature importance",
) -> Path:
    """Plot a horizontal ranking of feature importance magnitudes."""
    path = _output_path(output_path)
    if isinstance(max_features, bool) or not isinstance(max_features, int) or max_features < 1:
        raise DataValidationError("max_features must be a positive integer")
    values, names = _importance_values(importances)
    if feature_names is not None:
        names = [str(name) for name in feature_names]
        if len(names) != len(values):
            raise DataValidationError("feature_names must contain one name per importance value")
    finite = np.isfinite(values)
    if not finite.all():
        warnings.warn("Non-finite feature importances were omitted", RuntimeWarning)
    values = np.abs(values[finite])
    names = [name for name, keep in zip(names, finite) if keep]
    if values.size == 0:
        raise DataValidationError("No finite feature importances are available")
    order = np.argsort(values)[-max_features:]
    values = values[order]
    names = [names[index] for index in order]
    with _figure(path, figsize=(8.0, max(4.5, 0.32 * len(values) + 1.8))) as (fig, ax):
        bars = ax.barh(np.arange(len(values)), values, color=_ACCESSIBLE_COLORS[3])
        ax.set_yticks(np.arange(len(values)), names)
        ax.set_xlabel("Importance magnitude")
        ax.set_ylabel("Feature")
        ax.set_title(title)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2.0, f" {value:.3g}", va="center", fontsize=9)
        ax.set_xlim(0.0, max(float(values.max()) * 1.2, np.finfo(float).eps))
        fig.tight_layout()
    return path


def _comparison_values(value: Any) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    errors: dict[str, float] = {}
    if isinstance(value, Mapping):
        if isinstance(value.get("mean"), Mapping):
            mean_source = value["mean"]
            std_source = value.get("std", {})
            if not isinstance(std_source, Mapping):
                std_source = {}
            for name, mean_value in mean_source.items():
                if isinstance(mean_value, (int, float, np.number)) and np.isfinite(float(mean_value)):
                    clean_name = str(name).replace("score::", "")
                    means[clean_name] = float(mean_value)
                    std_value = std_source.get(name, std_source.get(clean_name, 0.0))
                    errors[clean_name] = float(std_value) if isinstance(std_value, (int, float, np.number)) and np.isfinite(float(std_value)) else 0.0
            return means, errors
        folds = value.get("fold_metrics", value.get("folds", value.get("fold_results")))
        if folds is not None:
            return _comparison_values(folds)
        for name, item in value.items():
            if isinstance(item, (int, float, np.number)) and np.isfinite(float(item)):
                means[str(name)] = float(item)
                errors[str(name)] = 0.0
        return means, errors
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.dtype != object and array.ndim > 0 and np.issubdtype(array.dtype, np.number):
            finite = array[np.isfinite(array)]
            if finite.size:
                means["score"] = float(np.mean(finite))
                errors["score"] = float(np.std(finite, ddof=0))
            return means, errors
        if len(value) and isinstance(value[0], Mapping):
            folds = list(value)
            names: set[str] = set()
            for fold in folds:
                for name, item in fold.items():
                    if name not in {"scores", "warnings", "metrics"} and isinstance(item, (int, float, np.number)) and np.isfinite(float(item)):
                        names.add(str(name))
                if isinstance(fold.get("scores"), Mapping):
                    names.update(f"score::{name}" for name in fold["scores"])
            for name in names:
                values = []
                for fold in folds:
                    if name.startswith("score::"):
                        item = fold.get("scores", {}).get(name.split("::", 1)[1])
                    else:
                        item = fold.get(name)
                    if isinstance(item, (int, float, np.number)) and np.isfinite(float(item)):
                        values.append(float(item))
                if values:
                    clean_name = name.replace("score::", "")
                    means[clean_name] = float(np.mean(values))
                    errors[clean_name] = float(np.std(values, ddof=0))
            return means, errors
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return means, errors
    if np.isfinite(scalar):
        means["score"] = scalar
        errors["score"] = 0.0
    return means, errors


def plot_model_comparison(
    results: Mapping[str, Any],
    output_path: Any,
    *,
    metrics: Sequence[str] | None = None,
    title: str = "Model comparison",
) -> Path:
    """Plot model metric means with cross-fold standard deviations when available."""
    path = _output_path(output_path)
    if not isinstance(results, Mapping) or not results:
        raise DataValidationError("results must be a non-empty mapping of model names to metrics")
    means: dict[str, dict[str, float]] = {}
    errors: dict[str, dict[str, float]] = {}
    for name, value in results.items():
        model_means, model_errors = _comparison_values(value)
        if not model_means:
            raise DataValidationError(f"Model '{name}' has no finite numeric comparison values")
        means[str(name)] = model_means
        errors[str(name)] = model_errors
    if metrics is None:
        selected = list(dict.fromkeys(metric for values in means.values() for metric in values))
    else:
        selected = list(metrics)
    if not selected:
        raise DataValidationError("No metrics are available for model comparison")
    figure_width = max(6.0, 4.2 * len(selected))
    with _figure(path, ncols=len(selected), figsize=(figure_width, 5.0)) as (fig, axes):
        axes = np.atleast_1d(axes)
        names = list(means)
        for axis, metric in zip(axes, selected):
            values = np.asarray([means[name].get(metric, np.nan) for name in names], dtype=float)
            standard_errors = np.asarray([errors[name].get(metric, 0.0) for name in names], dtype=float)
            valid = np.isfinite(values)
            positions = np.arange(len(names))
            axis.bar(
                positions,
                np.nan_to_num(values, nan=0.0),
                yerr=standard_errors,
                capsize=4,
                color=[_ACCESSIBLE_COLORS[index % len(_ACCESSIBLE_COLORS)] for index in range(len(names))],
                alpha=0.85,
            )
            axis.set_xticks(positions, names, rotation=35, ha="right")
            axis.set_title(str(metric))
            axis.set_ylabel("Metric value")
            axis.grid(axis="y", alpha=0.2)
            if not valid.all():
                axis.text(0.02, 0.95, "Missing values omitted", transform=axis.transAxes, va="top", fontsize=8)
        axes[0].set_title(title if len(selected) == 1 else f"{title}: {selected[0]}")
        fig.tight_layout()
    return path


def plot_embedding(
    X: Any,
    output_path: Any,
    *,
    labels: Any = None,
    method: str = "pca",
    title: str = "2D embedding",
    random_state: int = 42,
) -> Path:
    """Plot a 2D PCA embedding, falling back to PCA if optional TSNE is unavailable."""
    path = _output_path(output_path)
    matrix = _numeric_matrix(X, name="X")
    if matrix.shape[0] < 2:
        raise DataValidationError("Embedding requires at least two samples")
    finite_rows = np.isfinite(matrix).all(axis=1)
    if not finite_rows.all():
        warnings.warn(f"Omitted {int((~finite_rows).sum())} rows with non-finite feature values", RuntimeWarning)
        matrix = matrix[finite_rows]
    label_values = None
    if labels is not None:
        label_values = _finite_vector(labels, name="labels")
        if len(label_values) != finite_rows.size:
            raise DataValidationError("labels must contain one value per input row")
        label_values = label_values[finite_rows]
    if len(matrix) < 2:
        raise DataValidationError("Embedding requires at least two finite rows")
    normalized_method = str(method).lower()
    if normalized_method in {"tsne", "t-sne"}:
        try:
            from sklearn.manifold import TSNE
            perplexity = min(30.0, float(max(2, len(matrix) - 1)))
            if perplexity >= len(matrix):
                perplexity = float(len(matrix) - 1)
            coordinates = TSNE(n_components=2, random_state=random_state, perplexity=perplexity, init="pca").fit_transform(matrix)
        except (ImportError, ValueError) as exc:
            warnings.warn(f"TSNE unavailable ({exc}); falling back to PCA", RuntimeWarning)
            coordinates = PCA(n_components=2, random_state=random_state).fit_transform(matrix) if matrix.shape[1] > 1 else np.column_stack((matrix[:, 0], np.zeros(len(matrix))))
    elif normalized_method == "pca":
        coordinates = PCA(n_components=2, random_state=random_state).fit_transform(matrix) if matrix.shape[1] > 1 else np.column_stack((matrix[:, 0], np.zeros(len(matrix))))
    else:
        raise DataValidationError("method must be 'pca' or 'tsne'")
    explained_variance = ""
    if normalized_method == "pca" and matrix.shape[1] > 1:
        pca = PCA(n_components=2, random_state=random_state).fit(matrix)
        explained_variance = f" (explained variance: {pca.explained_variance_ratio_.sum():.1%})"
    with _figure(path, figsize=(7.2, 6.0)) as (fig, ax):
        if label_values is None:
            ax.scatter(coordinates[:, 0], coordinates[:, 1], s=28, alpha=0.8, color=_ACCESSIBLE_COLORS[0])
        else:
            unique = np.unique(label_values)
            if len(unique) <= 20:
                for index, label in enumerate(unique):
                    mask = label_values == label
                    ax.scatter(
                        coordinates[mask, 0], coordinates[mask, 1], s=28, alpha=0.8,
                        color=_ACCESSIBLE_COLORS[index % len(_ACCESSIBLE_COLORS)], label=str(label),
                    )
                ax.legend(title="Label", fontsize=8, bbox_to_anchor=(1.02, 1.0), loc="upper left")
            else:
                scatter = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=label_values, s=28, alpha=0.8, cmap="viridis")
                fig.colorbar(scatter, ax=ax, label="Label")
        ax.set_title(f"{title}{explained_variance}")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.grid(alpha=0.15)
        fig.tight_layout()
    return path
