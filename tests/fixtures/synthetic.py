from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def synthetic_frame(n_samples: int = 240, n_features: int = 8, seed: int = 42) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=max(2, n_features - 2),
        n_redundant=0, random_state=seed, class_sep=1.2,
    )
    frame = pd.DataFrame(X, columns=[f"feature_{index}" for index in range(n_features)])
    frame["site"] = np.where(frame["feature_0"] > 0, "site_a", "site_b")
    frame.loc[frame.index[::29], "feature_1"] = np.nan
    frame["label"] = np.where(y == 1, "positive", "negative")
    frame.attrs["synthetic"] = True
    return frame


def synthetic_array(n_samples: int = 160, n_features: int = 6, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=max(2, n_features - 1),
        n_redundant=0, random_state=seed,
    )
    return X.astype(np.float32), y.astype(np.int64)
