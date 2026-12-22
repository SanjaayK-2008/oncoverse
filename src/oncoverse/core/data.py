import math
from numbers import Real

import numpy as np

from ..random_seeds import validate_random_seed
from .validation import as_float_array


def train_test_split(X, y=None, *, test_size: float = 0.2, seed: int = 42):
    values = as_float_array(X, name="X", ndim=2)
    sample_count = values.shape[0]
    if sample_count < 2:
        raise ValueError("X must contain at least two samples")
    if isinstance(test_size, (bool, np.bool_)) or not isinstance(test_size, Real):
        raise ValueError("test_size must be a finite fraction between 0 and 1")
    fraction = float(test_size)
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("test_size must be a finite fraction between 0 and 1")
    test_count = math.ceil(sample_count * fraction)
    if test_count >= sample_count:
        raise ValueError("test_size must leave at least one training sample")

    targets = None
    if y is not None:
        try:
            targets = np.asarray(y)
        except (TypeError, ValueError) as exc:
            raise ValueError("y must be a regular one- or two-dimensional array") from exc
        if targets.ndim not in (1, 2):
            raise ValueError("y must have one or two dimensions")
        if targets.shape[0] != sample_count:
            raise ValueError("X and y must contain the same number of samples")

    validated_seed = validate_random_seed(seed)
    indices = np.random.default_rng(validated_seed).permutation(sample_count)
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    X_train, X_test = values[train_indices], values[test_indices]

    if targets is None:
        return X_train, X_test
    return X_train, X_test, targets[train_indices], targets[test_indices]
