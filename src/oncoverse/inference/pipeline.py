from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .predictor import Predictor


class InferencePipeline:
    def __init__(self, checkpoint_path: str | Path, *, transforms: list[tuple[str, Any]] | None = None, device: str = "cpu"):
        self.predictor = Predictor(checkpoint_path, device=device)
        self.transforms = list(transforms or [])

    def predict(self, data: Any, *, threshold: float = 0.5) -> pd.DataFrame:
        transformed = data
        for _, transform in self.transforms:
            transformed = transform(transformed)
        return self.predictor.predict(transformed, return_dataframe=True, threshold=threshold)

    def predict_proba(self, data: Any) -> pd.DataFrame:
        transformed = data
        for _, transform in self.transforms:
            transformed = transform(transformed)
        return self.predictor.predict_proba(transformed, return_dataframe=True)

    def __call__(self, data: Any, *, threshold: float = 0.5) -> pd.DataFrame:
        return self.predict(data, threshold=threshold)


def predict_from_checkpoint(checkpoint_path: str | Path, data: Any, *, return_proba: bool = False, threshold: float = 0.5, device: str = "cpu") -> Any:
    predictor = Predictor(checkpoint_path, device=device)
    return predictor.predict_proba(data) if return_proba else predictor.predict(data, threshold=threshold)
