"""Small validation adapters shared by the research validation modules.

Array inspection and numeric-vector validation deliberately delegate to the
established evaluation layer so that shape, alignment, and finiteness rules do
not drift between research and production metrics.
"""
from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np

from ...core.exceptions import DataValidationError
from ...evaluation.metrics import _inspect_probability_array


def probability_matrix(
    values: Any,
    *,
    n_samples: int | None = None,
    name: str = "probabilities",
    allow_single_column: bool = True,
) -> np.ndarray:
    """Return finite probabilities as a two-dimensional, row-normalized array."""
    if n_samples is None:
        # _inspect_probability_array needs a concrete row count. Discover that
        # count first; all substantive checks remain in the shared evaluator.
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        try:
            array = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"{name} must be a regular array") from exc
        if array.ndim == 0:
            raise DataValidationError(f"{name} must have a sample dimension")
        n_samples = int(array.shape[0])
    inspected, error = _inspect_probability_array(values, n_samples, name=name)
    if error:
        raise DataValidationError(error)
    if inspected is None:
        raise DataValidationError(f"{name} is required")
    if inspected.shape[1] == 1:
        if not allow_single_column:
            raise DataValidationError(f"{name} must contain at least two columns")
    elif not np.allclose(inspected.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
        raise DataValidationError(f"{name} rows must sum to one")
    return inspected


def classification_probabilities(
    values: Any,
    *,
    n_samples: int | None = None,
    name: str = "probabilities",
) -> np.ndarray:
    """Return two or more probability columns, expanding binary one-column input."""
    matrix = probability_matrix(values, n_samples=n_samples, name=name)
    if matrix.shape[1] == 1:
        matrix = np.column_stack((1.0 - matrix[:, 0], matrix[:, 0]))
    if matrix.shape[1] < 2:
        raise DataValidationError(f"{name} must describe binary or multiclass probabilities")
    return matrix


def positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise DataValidationError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise DataValidationError(f"{name} must be at least {minimum}")
    return result


def probability_level(value: Any, name: str, *, allow_zero: bool = False, allow_one: bool = True) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DataValidationError(f"{name} must be a finite number")
    result = float(value)
    lower_ok = result >= 0.0 if allow_zero else result > 0.0
    upper_ok = result <= 1.0 if allow_one else result < 1.0
    if not np.isfinite(result) or not lower_ok or not upper_ok:
        bounds = "between 0 and 1" if allow_zero and allow_one else "strictly between 0 and 1"
        raise DataValidationError(f"{name} must be {bounds}")
    return result


def finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DataValidationError(f"{name} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise DataValidationError(f"{name} must be a finite number")
    return result


def finite_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None
