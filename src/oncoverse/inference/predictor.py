from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import InferenceError
from ..data.loader import detect_format
from ..models.checkpoint import load_checkpoint
from ..utils.io import save_dataframe


class Predictor:
    def __init__(self, checkpoint_path: str | Path, *, device: str = "cpu"):
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint = load_checkpoint(self.checkpoint_path, map_location=device)
        self.model = self.checkpoint["model"]
        self.preprocessor = self.checkpoint.get("preprocessor")
        self.target_encoder = self.checkpoint.get("target_encoder")
        self.class_names = self.checkpoint.get("class_names")
        self.feature_names = self.checkpoint.get("feature_names")
        self.task = getattr(self.model, "task", "classification")
        self.device = device

    def _prepare(self, data: Any) -> tuple[Any, int]:
        if isinstance(data, pd.DataFrame):
            frame = data.copy()
            if self.preprocessor is not None:
                required = list(self.preprocessor.numeric_columns + self.preprocessor.categorical_columns)
                missing = [column for column in required if column not in frame.columns]
                if missing:
                    raise InferenceError(f"Missing required input columns: {missing}")
                frame = frame[required]
                return self.preprocessor.transform(frame), len(frame)
            return frame.to_numpy(dtype=np.float32), len(frame)
        if isinstance(data, pd.Series):
            return self._prepare(data.to_frame().T)
        if isinstance(data, dict):
            return self._prepare(pd.DataFrame([data]))
        if isinstance(data, (list, tuple)):
            array = np.asarray(data)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            if array.ndim != 2:
                raise InferenceError("Prediction input must be one- or two-dimensional")
            return array, len(array)
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                data = data.reshape(1, -1)
            if data.ndim != 2:
                raise InferenceError("Prediction input must be one- or two-dimensional")
            return data, len(data)
        raise InferenceError(f"Unsupported prediction input type: {type(data).__name__}")

    def predict(self, data: Any, *, return_dataframe: bool = False, threshold: float = 0.5) -> Any:
        prepared, count = self._prepare(data)
        predictions = self.model.predict(prepared, threshold=threshold) if getattr(self.model, "model_kind", None) == "torch" else self.model.predict(prepared)
        if self.target_encoder is not None:
            predictions = self.target_encoder.inverse_transform(np.asarray(predictions, dtype=int))
        if return_dataframe:
            return pd.DataFrame({"prediction": predictions})
        return predictions

    def predict_proba(self, data: Any, *, return_dataframe: bool = False) -> Any:
        prepared, _ = self._prepare(data)
        if getattr(self.model, "model_kind", None) == "torch":
            probabilities = self.model.predict_proba(prepared, device=self.device)
        else:
            try:
                probabilities = self.model.predict_proba(prepared)
            except NotImplementedError as exc:
                raise InferenceError("This model does not support probability estimates") from exc
        names = self.class_names or [str(index) for index in range(probabilities.shape[1])]
        if len(names) != probabilities.shape[1]:
            names = [str(index) for index in range(probabilities.shape[1])]
        if return_dataframe:
            return pd.DataFrame(probabilities, columns=[f"probability_{name}" for name in names])
        return probabilities

    def predict_records(self, data: Any, *, threshold: float = 0.5) -> list[dict[str, Any]]:
        prepared, _ = self._prepare(data)
        predictions = self.predict(prepared, threshold=threshold)
        try:
            probabilities = self.predict_proba(prepared)
        except InferenceError:
            probabilities = None
        records = []
        names = self.class_names or [str(index) for index in range(probabilities.shape[1])] if probabilities is not None else []
        for index, prediction in enumerate(predictions):
            record = {"prediction": prediction.item() if hasattr(prediction, "item") else prediction}
            if probabilities is not None:
                record.update({f"probability_{name}": float(probabilities[index, column]) for column, name in enumerate(names)})
            records.append(record)
        return records

    def export(self, data: Any, path: str | Path, *, threshold: float = 0.5) -> Path:
        records = self.predict_records(data, threshold=threshold)
        return save_dataframe(pd.DataFrame(records), path)
