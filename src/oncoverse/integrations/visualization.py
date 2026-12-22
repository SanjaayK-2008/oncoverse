from __future__ import annotations

from typing import Any

import numpy as np

from .conversion import feature_matrix
from .lazy import import_api


def _line_data(x: Any, y: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
    x_values = feature_matrix(x, name="x", ndim=1)
    y_values = None if y is None else feature_matrix(y, name="y", ndim=1)
    if y_values is not None and y_values.shape != x_values.shape:
        raise ValueError("x and y must be aligned one-dimensional arrays")
    return x_values, y_values


def _labels(values: Any, name: str) -> np.ndarray:
    try:
        labels = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a regular one-dimensional array") from exc
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    return labels


def _set_labels(axes: Any, title: str | None, xlabel: str | None, ylabel: str | None) -> None:
    if title is not None:
        axes.set_title(title)
    if xlabel is not None:
        axes.set_xlabel(xlabel)
    if ylabel is not None:
        axes.set_ylabel(ylabel)


def plot_lines(
    x: Any,
    y: Any = None,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Plot lines with matplotlib and return the live figure and axes."""
    x_values, y_values = _line_data(x, y)
    pyplot = import_api("matplotlib", "pyplot")
    figure, axes = pyplot.subplots()
    if y_values is None:
        axes.plot(x_values, **kwargs)
    else:
        axes.plot(x_values, y_values, **kwargs)
    _set_labels(axes, title, xlabel, ylabel)
    return figure, axes


def plot_histogram(
    values: Any,
    bins: Any = "auto",
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Plot a histogram with matplotlib and return the live figure and axes."""
    data = feature_matrix(values, name="values", ndim=(1, 2))
    pyplot = import_api("matplotlib", "pyplot")
    figure, axes = pyplot.subplots()
    axes.hist(data, bins=bins, **kwargs)
    _set_labels(axes, title, xlabel, ylabel)
    return figure, axes


def plot_confusion_matrix(
    y_true: Any,
    y_pred: Any,
    labels: Any = None,
    *,
    normalize: bool = False,
    title: str | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Plot a confusion matrix with matplotlib and return the live figure and axes."""
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be boolean")
    pyplot = import_api("matplotlib", "pyplot")
    confusion_matrix = import_api("scikit-learn", "metrics.confusion_matrix")
    true = _labels(y_true, "y_true")
    pred = _labels(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must be aligned")
    matrix = confusion_matrix(true, pred, labels=labels).astype(float)
    if normalize:
        total = matrix.sum()
        if total == 0:
            raise ValueError("cannot normalize an empty confusion matrix")
        matrix /= total
    figure, axes = pyplot.subplots()
    axes.imshow(matrix, **kwargs)
    _set_labels(axes, title, "Predicted label", "True label")
    return figure, axes


def plotly_scatter(
    x: Any,
    y: Any = None,
    *,
    mode: str = "markers",
    title: str | None = None,
    **kwargs: Any,
) -> Any:
    """Create and return a live Plotly scatter figure."""
    x_values, y_values = _line_data(x, y)
    if not isinstance(mode, str) or not mode:
        raise ValueError("mode must be a non-empty string")
    graph_objects = import_api("plotly", "graph_objects")
    horizontal = np.arange(x_values.shape[0]) if y_values is None else x_values
    vertical = x_values if y_values is None else y_values
    scatter = graph_objects.Scatter(x=horizontal, y=vertical, mode=mode, **kwargs)
    layout = None if title is None else {"title": title}
    return graph_objects.Figure(data=scatter, layout=layout)


def plotly_histogram(
    values: Any,
    bins: Any = None,
    *,
    title: str | None = None,
    **kwargs: Any,
) -> Any:
    """Create and return a live Plotly histogram figure."""
    data = feature_matrix(values, name="values", ndim=1)
    graph_objects = import_api("plotly", "graph_objects")
    histogram = graph_objects.Histogram(x=data, bins=bins, **kwargs)
    layout = None if title is None else {"title": title}
    return graph_objects.Figure(data=histogram, layout=layout)


def plotly_lines(x: Any, y: Any = None, *, title: str | None = None) -> Any:
    """Create and return a live Plotly line figure."""
    return plotly_scatter(x, y, mode="lines", title=title)


plot_line = plot_lines


__all__ = [
    "plot_confusion_matrix", "plot_histogram", "plot_line", "plot_lines",
    "plotly_histogram", "plotly_lines", "plotly_scatter",
]
