from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .conversion import feature_matrix, to_numpy, validate_xy
from .lazy import OptionalDependencyError, import_api, require


def load_table(
    path: str | Path,
    format: str | None = None,
    backend: str = "auto",
    **kwargs: Any,
) -> Any:
    """Load a local CSV, Parquet, or NPY file into its native array or frame."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Data file does not exist: {file_path}")
    selected_format = file_path.suffix if format is None else str(format)
    selected_format = selected_format.lower().lstrip(".")
    if selected_format not in {"csv", "parquet", "npy"}:
        raise ValueError("format must be 'csv', 'parquet', or 'npy'")
    if not isinstance(backend, str) or backend.lower() not in {"auto", "numpy", "pandas", "polars"}:
        raise ValueError("backend must be 'auto', 'numpy', 'pandas', or 'polars'")
    selected_backend = backend.lower()
    if selected_format == "npy":
        if selected_backend not in {"auto", "numpy"}:
            raise ValueError("NPY files require backend='auto' or backend='numpy'")
        kwargs.setdefault("allow_pickle", False)
        return np.load(file_path, **kwargs)
    if selected_backend == "numpy":
        raise ValueError("CSV and Parquet require backend='pandas' or backend='polars'")
    if selected_backend == "auto":
        try:
            require("pandas")
        except OptionalDependencyError:
            selected_backend = "polars"
        else:
            selected_backend = "pandas"
    if selected_backend == "pandas":
        return import_api("pandas", f"read_{selected_format}")(file_path, **kwargs)
    polars = import_api("polars", "read_csv" if selected_format == "csv" else "scan_parquet")
    result = polars(file_path, **kwargs)
    return result if selected_format == "csv" else result.collect()


def _missing_mask(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind in "fc":
        return np.isnan(values)
    if values.dtype.kind in "mM":
        return np.isnat(values)
    mask = np.zeros(values.shape, dtype=bool)
    for index, value in np.ndenumerate(values):
        if value is None or type(value).__name__ in {"NAType", "NaTType"}:
            mask[index] = True
        elif isinstance(value, (float, np.floating)) and np.isnan(value):
            mask[index] = True
    return mask


def _infinite_mask(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind in "fc":
        return np.isinf(values)
    mask = np.zeros(values.shape, dtype=bool)
    if values.dtype.kind == "O":
        for index, value in np.ndenumerate(values):
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                mask[index] = True
    return mask


def validate_dataset(X: Any, y: Any = None, *, allow_nan: bool = False) -> dict[str, Any]:
    """Validate array-like data and return a JSON-friendly dataset summary."""
    if not isinstance(allow_nan, (bool, np.bool_)):
        raise ValueError("allow_nan must be boolean")
    try:
        original = to_numpy(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a regular numeric array or frame") from exc
    values, targets = validate_xy(original, y, allow_nan=bool(allow_nan))
    summary: dict[str, Any] = {
        "shape": tuple(values.shape),
        "dtype": str(original.dtype),
        "n_samples": int(values.shape[0]),
        "n_features": int(values.shape[1]) if values.ndim == 2 else None,
        "missing": int(np.isnan(values).sum()),
        "infinite": int(np.isinf(values).sum()),
        "y": None,
    }
    if targets is not None:
        if targets.size == 0 or targets.dtype.kind == "c":
            raise ValueError("y must be a non-empty real or categorical array")
        missing = _missing_mask(targets)
        infinite = _infinite_mask(targets)
        if not allow_nan and missing.any():
            raise ValueError("y must not contain missing values")
        if infinite.any():
            raise ValueError("y must not contain infinite values")
        target_summary: dict[str, Any] = {
            "shape": tuple(targets.shape),
            "dtype": str(targets.dtype),
            "missing": int(missing.sum()),
            "infinite": int(infinite.sum()),
            "n_classes": None,
        }
        if targets.ndim == 1 and not missing.any():
            try:
                target_summary["n_classes"] = int(np.unique(targets).size)
            except TypeError:
                pass
        summary["y"] = target_summary
    return summary


def ttest_ind(a: Any, b: Any, **kwargs: Any) -> Any:
    """Run SciPy's independent two-sample t-test."""
    left = feature_matrix(a, name="a", ndim=1)
    right = feature_matrix(b, name="b", ndim=1)
    return import_api("scipy", "stats.ttest_ind")(left, right, **kwargs)


def mannwhitneyu(x: Any, y: Any, **kwargs: Any) -> Any:
    """Run SciPy's Mann-Whitney U rank test."""
    left = feature_matrix(x, name="x", ndim=1)
    right = feature_matrix(y, name="y", ndim=1)
    return import_api("scipy", "stats.mannwhitneyu")(left, right, **kwargs)


def describe(a: Any, **kwargs: Any) -> Any:
    """Compute descriptive statistics with SciPy."""
    values = feature_matrix(a, name="a", ndim=(1, 2))
    return import_api("scipy", "stats.describe")(values, **kwargs)


def solve(a: Any, b: Any, **kwargs: Any) -> np.ndarray:
    """Solve a validated square linear system with SciPy."""
    matrix = feature_matrix(a, name="a", ndim=2)
    rhs = feature_matrix(b, name="b", ndim=(1, 2))
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("a must be square")
    if rhs.shape[0] != matrix.shape[0]:
        raise ValueError("b rows must match a rows")
    return np.asarray(import_api("scipy", "linalg.solve")(matrix, rhs, **kwargs))


def eigh(a: Any, b: Any = None, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
    """Compute a symmetric or generalized eigendecomposition with SciPy."""
    matrix = feature_matrix(a, name="a", ndim=2)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("a must be square")
    second = None if b is None else feature_matrix(b, name="b", ndim=2)
    if second is not None and second.shape != matrix.shape:
        raise ValueError("b must be square and match a")
    result = import_api("scipy", "linalg.eigh")(matrix, second, **kwargs)
    return np.asarray(result[0]), np.asarray(result[1])


def minimize(
    fun: Callable[..., Any],
    x0: Any,
    method: str | Callable[..., Any] = "BFGS",
    **kwargs: Any,
) -> Any:
    """Minimize a callable objective with SciPy."""
    if not callable(fun):
        raise TypeError("fun must be callable")
    initial = feature_matrix(x0, name="x0", ndim=1)
    return import_api("scipy", "optimize.minimize")(fun, initial, method=method, **kwargs)


def csr_matrix(data: Any, shape: tuple[int, ...] | None = None, dtype: Any = None) -> Any:
    """Construct a SciPy compressed-sparse-row matrix without densifying sparse input."""
    sparse = import_api("scipy", "sparse")
    values = data if sparse.issparse(data) else feature_matrix(data, name="data", ndim=2)
    return sparse.csr_matrix(values, shape=shape, dtype=dtype)


def cdist(
    X: Any,
    Y: Any,
    metric: str | Callable[[Any, Any], float] = "euclidean",
    **kwargs: Any,
) -> np.ndarray:
    """Compute pairwise distances with SciPy."""
    left = feature_matrix(X, name="X", ndim=2)
    right = feature_matrix(Y, name="Y", ndim=2)
    if left.shape[1] != right.shape[1]:
        raise ValueError("X and Y must have the same number of columns")
    return np.asarray(import_api("scipy", "spatial.distance.cdist")(left, right, metric=metric, **kwargs))


def butter(
    order: int,
    cutoff: Any,
    btype: str = "low",
    analog: bool = False,
    output: str = "ba",
    **kwargs: Any,
) -> Any:
    """Design a Butterworth filter with SciPy."""
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral) or order < 1:
        raise ValueError("order must be a positive integer")
    if output not in {"ba", "zoh", "sos"}:
        raise ValueError("output must be 'ba', 'zoh', or 'sos'")
    return import_api("scipy", "signal.butter")(
        int(order), cutoff, btype=btype, analog=analog, output=output, **kwargs
    )


def sosfiltfilt(sos: Any, x: Any, **kwargs: Any) -> np.ndarray:
    """Apply zero-phase second-order-section filtering with SciPy."""
    coefficients = feature_matrix(sos, name="sos", ndim=2)
    values = feature_matrix(x, name="x", ndim=(1, 2))
    return np.asarray(import_api("scipy", "signal.sosfiltfilt")(coefficients, values, **kwargs))


__all__ = [
    "butter", "cdist", "csr_matrix", "describe", "eigh", "load_table",
    "mannwhitneyu", "minimize", "solve", "sosfiltfilt", "ttest_ind",
    "validate_dataset",
]
