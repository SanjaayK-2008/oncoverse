from __future__ import annotations

from math import ceil
from typing import Any

import numpy as np

from .arrays import as_float_array
from .reproducibility import validate_random_seed


def train_test_split(
    X: Any,
    y: Any = None,
    *,
    test_size: float | int = 0.2,
    seed: int = 42,
) -> tuple[Any, ...]:
    features = np.asarray(X)
    if features.ndim < 2 or features.shape[0] < 2:
        raise ValueError("X must be a two-dimensional array with at least two samples")
    checked = as_float_array(features, name="X", ndim=2)
    n_samples = checked.shape[0]
    if y is not None:
        target = np.asarray(y)
        if target.ndim == 0 or target.shape[0] != n_samples:
            raise ValueError("X and y must contain the same number of samples")
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise ValueError("test_size must be a fraction or integer")
    if isinstance(test_size, float) and (not 0 < test_size < 1):
        raise ValueError("test_size fraction must be between 0 and 1")
    if isinstance(test_size, int) and (test_size < 2 or n_samples - test_size < 2):
        raise ValueError("test_size integer must be at least 2 and leave at least two training samples")
    n_test = ceil(n_samples * test_size) if isinstance(test_size, float) else test_size
    if n_samples - n_test < 2:
        raise ValueError("The split must leave at least two training samples")
    value = validate_random_seed(seed)
    indices = np.random.default_rng(value).permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    if y is None:
        return checked[train_indices], checked[test_indices]
    return checked[train_indices], checked[test_indices], target[train_indices], target[test_indices]
