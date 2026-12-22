import numpy as np

from .validation import as_float_array


class MissingValueImputer:
    def __init__(self, strategy: str = "mean", fill_value: float = 0.0):
        if strategy not in ("mean", "median", "constant"):
            raise ValueError("strategy must be 'mean', 'median', or 'constant'")
        self.strategy = strategy
        self.fill_value = None
        self.statistics_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        if strategy == "constant":
            try:
                value = float(fill_value)
            except (TypeError, ValueError) as exc:
                raise ValueError("fill_value must be a finite number") from exc
            if not np.isfinite(value):
                raise ValueError("fill_value must be a finite number")
            self.fill_value = value

    def fit(self, X):
        values = as_float_array(X, name="X", ndim=2, allow_nan=True)
        if self.strategy == "constant":
            self.statistics_ = np.full(values.shape[1], self.fill_value, dtype=np.float64)
        else:
            all_missing = np.isnan(values).all(axis=0)
            if all_missing.any():
                columns = np.flatnonzero(all_missing).tolist()
                raise ValueError(
                    f"{self.strategy} imputation cannot fit all-missing columns: {columns}"
                )
            reducer = np.nanmean if self.strategy == "mean" else np.nanmedian
            self.statistics_ = reducer(values, axis=0)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        if self.statistics_ is None:
            raise RuntimeError("MissingValueImputer must be fitted before transform")
        values = as_float_array(X, name="X", ndim=2, allow_nan=True)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data")
        return np.where(np.isnan(values), self.statistics_, values)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
