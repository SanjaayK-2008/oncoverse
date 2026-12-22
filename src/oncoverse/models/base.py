from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseModel(ABC):
    model_kind = "base"
    supports_probability = False

    @abstractmethod
    def fit(self, X: Any, y: Any = None, **kwargs: Any) -> "BaseModel":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: Any) -> Any:
        raise NotImplementedError

    def predict_proba(self, X: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} does not support probability predictions")

    def score(self, X: Any, y: Any) -> float:
        from sklearn.metrics import accuracy_score, r2_score
        predictions = self.predict(X)
        return float(r2_score(y, predictions) if getattr(self, "task", "classification") == "regression" else accuracy_score(y, predictions))

    def save(self, path: str | Path, **kwargs: Any) -> Path:
        from .checkpoint import save_checkpoint
        return save_checkpoint(self, path, **kwargs)
