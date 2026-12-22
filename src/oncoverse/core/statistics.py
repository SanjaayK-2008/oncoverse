from __future__ import annotations

from typing import Any

import numpy as np

from .arrays import as_float_array


def summary_statistics(values: Any, *, axis: int | None = 0, ddof: int = 0) -> dict[str, Any]:
    array = as_float_array(values, name="values")
    if axis is not None:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise ValueError("axis must be an integer or None")
        if axis not in (0, 1, -1, -2) or axis >= array.ndim or axis < -array.ndim:
            raise ValueError("axis is out of bounds")
        axis = axis % array.ndim
    count = int(array.shape[axis] if axis is not None else array.size)
    if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0 or ddof >= count:
        raise ValueError("ddof must be non-negative and smaller than the observation count")
    q25, median, q75 = np.percentile(array, [25, 50, 75], axis=axis)
    variance = np.var(array, axis=axis, ddof=ddof)
    return {
        "count": count,
        "mean": np.mean(array, axis=axis),
        "variance": variance,
        "std": np.sqrt(variance),
        "min": np.min(array, axis=axis),
        "q25": q25,
        "median": median,
        "q75": q75,
        "max": np.max(array, axis=axis),
    }
