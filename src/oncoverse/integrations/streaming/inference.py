"""Window-based streaming inference for OncoVerse checkpoints and callables."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from ...core.exceptions import DataValidationError, InferenceError
from ...inference.predictor import Predictor
from ...utils.device import get_device
from .contracts import invoke_callback, nonnegative_float, positive_int
from .engine import StreamDataValidator
from .monitoring import json_safe
from .windows import Window, WindowBuffer, rows_from_data


@dataclass(frozen=True, slots=True)
class ModelSuitability:
    """Structural streaming-suitability assessment, not a latency guarantee."""

    suitable: bool
    mode: str
    model_kind: str
    task: str
    expected_features: int | None
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suitable": self.suitable,
            "mode": self.mode,
            "model_kind": self.model_kind,
            "task": self.task,
            "expected_features": self.expected_features,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class StreamPrediction:
    """One inference output batch aligned to a source window."""

    prediction: Any
    window_index: int
    window_start_timestamp: float
    window_end_timestamp: float
    prediction_timestamp: float
    window_size: int
    stride: int
    row_start: int
    row_end: int
    inference_latency_ms: float
    probabilities: Any = None
    confidence: Any = None
    start_sequence: int | None = None
    end_sequence: int | None = None
    session_id: str | None = None

    @property
    def size(self) -> int:
        return self.row_end - self.row_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "window_index": self.window_index,
            "prediction": json_safe(self.prediction),
            "probabilities": json_safe(self.probabilities),
            "confidence": json_safe(self.confidence),
            "window_start_timestamp": self.window_start_timestamp,
            "window_end_timestamp": self.window_end_timestamp,
            "prediction_timestamp": self.prediction_timestamp,
            "start_sequence": self.start_sequence,
            "end_sequence": self.end_sequence,
            "window_size": self.window_size,
            "stride": self.stride,
            "row_start": self.row_start,
            "row_end": self.row_end,
            "inference_latency_ms": self.inference_latency_ms,
        }


def _as_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    if isinstance(value, pd.Series):
        value = value.to_numpy()
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise InferenceError("model output must be a regular array") from exc


def _prediction_array(value: Any, count: int) -> np.ndarray:
    array = _as_array(value)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array.reshape(-1)
    if array.ndim != 1 or len(array) != count:
        raise InferenceError(
            f"model returned {len(array) if array.ndim else 1} predictions for {count} rows"
        )
    return array


def _probability_array(value: Any, count: int) -> np.ndarray:
    array = _as_array(value)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[0] != count or array.shape[1] == 0:
        raise InferenceError(f"model probabilities must have {count} rows")
    try:
        numeric = array.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise InferenceError("model probabilities must be numeric") from exc
    if not np.isfinite(numeric).all() or np.any(numeric < 0) or np.any(numeric > 1):
        raise InferenceError("model probabilities must be finite values in [0, 1]")
    return numeric


class StreamingInference:
    """Adapt a fixed-input model to timestamped sliding windows.

    Exactly one of ``checkpoint_path``, ``predictor``, or ``model`` is required.
    Arbitrary callables must declare ``streaming_suitable = True`` or provide
    ``expected_features``; known stateful models are rejected unless suitability
    is explicitly overridden for controlled evaluation.
    """

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        predictor: Predictor | None = None,
        model: Any = None,
        window_size: int = 16,
        stride: int | None = None,
        batch_size: int = 32,
        device: str = "cpu",
        include_probabilities: bool = True,
        output_is_probabilities: bool | str = "auto",
        threshold: float = 0.5,
        emit_partial: bool = True,
        max_chunk_samples: int = 4096,
        timestamp_delay: float = 0.0,
        timestamp_lateness: float = 0.0,
        max_pending_chunks: int = 256,
        drop_late: bool = True,
        check_sequence: bool = True,
        expected_sequence: int | None = 0,
        allow_out_of_order: bool = False,
        expected_features: int | None = None,
        require_suitable: bool = True,
    ):
        provided = sum(
            value is not None for value in (checkpoint_path, predictor, model)
        )
        if provided != 1:
            raise ValueError("provide exactly one of checkpoint_path, predictor, or model")
        if predictor is not None and not isinstance(predictor, Predictor):
            raise TypeError("predictor must be an OncoVerse Predictor")
        self.batch_size = positive_int(batch_size, "batch_size")
        self.include_probabilities = bool(include_probabilities)
        if output_is_probabilities not in {"auto", True, False}:
            raise ValueError("output_is_probabilities must be 'auto', True, or False")
        self.output_is_probabilities = output_is_probabilities
        if isinstance(threshold, (bool, np.bool_)) or not isinstance(
            threshold, (int, float, np.number)
        ) or not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
            raise ValueError("threshold must be a finite number in [0, 1]")
        self.threshold = float(threshold)
        self.device = str(get_device(device))
        if checkpoint_path is not None:
            predictor = Predictor(checkpoint_path, device=self.device)
        self.predictor = predictor
        self.model = predictor.model if predictor is not None else model
        if not callable(self.model) and not callable(getattr(self.model, "predict", None)):
            raise InferenceError("model must be callable or expose predict()")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.task = str(
            getattr(predictor, "task", None)
            or getattr(self.model, "task", None)
            or "classification"
        )
        self.class_names = list(predictor.class_names) if predictor is not None and predictor.class_names else None
        if self.class_names is None:
            classes = getattr(self.model, "classes_", None)
            if classes is not None:
                self.class_names = [json_safe(value) for value in classes]
        self.expected_features = self._resolve_expected_features(expected_features)
        self.suitability = self._assess_suitability(bool(require_suitable))
        if require_suitable and not self.suitability.suitable:
            raise InferenceError(
                "model is not verified suitable for windowed real-time inference: "
                + "; ".join(self.suitability.reasons)
                + ". Declare streaming_suitable/expected_features or explicitly set require_suitable=False."
            )
        self.validator = StreamDataValidator(
            max_chunk_samples=max_chunk_samples,
            check_sequence=check_sequence,
            expected_sequence=expected_sequence,
            allow_out_of_order=allow_out_of_order,
        )
        self.buffer = WindowBuffer(
            window_size,
            stride,
            max_delay=timestamp_delay,
            lateness_tolerance=timestamp_lateness,
            max_pending_chunks=max_pending_chunks,
            drop_late=drop_late,
            max_chunk_samples=max_chunk_samples,
            emit_partial=emit_partial,
        )
        self.window_size = self.buffer.windows.window_size
        self.stride = self.buffer.windows.stride

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str | Path, **kwargs: Any
    ) -> "StreamingInference":
        return cls(checkpoint_path=checkpoint_path, **kwargs)

    @property
    def preprocessor(self) -> None:
        """Checkpoint preprocessing remains owned by :class:`Predictor`."""
        return None

    def _resolve_expected_features(self, explicit: int | None) -> int | None:
        if explicit is not None:
            return positive_int(explicit, "expected_features")
        if self.predictor is not None and self.predictor.feature_names:
            return len(self.predictor.feature_names)
        value = getattr(self.model, "n_features_in_", None)
        if value is not None:
            try:
                return positive_int(value, "n_features_in_")
            except ValueError:
                pass
        value = getattr(self.model, "input_dim", None)
        if value is not None:
            try:
                return positive_int(value, "input_dim")
            except ValueError:
                pass
        if self.predictor is not None:
            config = self.predictor.checkpoint.get("model_config", {})
            value = config.get("input_dim")
            if value is not None:
                try:
                    return positive_int(value, "input_dim")
                except ValueError:
                    pass
        return None

    def _assess_suitability(self, require_suitable: bool) -> ModelSuitability:
        kind = str(getattr(self.model, "model_kind", type(self.model).__name__))
        module = type(self.model).__module__.lower()
        reasons: list[str] = []
        warnings = [
            "Structural suitability does not guarantee latency or throughput; benchmark on target hardware.",
            "Windows are independent and carry no hidden state between inferences.",
        ]
        stateful = bool(
            getattr(self.model, "stateful", False)
            or getattr(self.model, "requires_full_sequence", False)
            or getattr(self.model, "is_recurrent", False)
            or getattr(self.model, "streaming_suitable", None) is False
        )
        if any(token in module for token in ("recurrent", "lstm", "gru")):
            stateful = True
        checkpoint_metadata: Mapping[str, Any] = {}
        if self.predictor is not None:
            checkpoint_metadata = self.predictor.checkpoint.get("config", {}) or {}
            extra = self.predictor.checkpoint.get("extra", {}) or {}
            checkpoint_metadata = {**checkpoint_metadata, **extra}
        explicit = getattr(self.model, "streaming_suitable", None) is True or bool(
            checkpoint_metadata.get("streaming_suitable", False)
        )
        mode = "tabular_predictor" if self.predictor is not None else "model"
        suitable = False
        if stateful:
            reasons.append("model is marked stateful, recurrent, or explicitly unsuitable")
        elif kind == "sklearn" or module.startswith("sklearn"):
            mode = "tabular_predictor" if self.predictor is not None else "tabular_model"
            suitable = self.expected_features is not None or (
                self.predictor is not None and self.predictor.preprocessor is not None
            )
            if suitable:
                reasons.append("known fixed-feature batch tabular predictor")
            else:
                reasons.append("fixed input feature count could not be determined")
        elif explicit:
            suitable = True
            reasons.append("model explicitly declares independent window inference suitable")
        elif callable(self.model) and not hasattr(self.model, "predict"):
            suitable = self.expected_features is not None
            if suitable:
                reasons.append("callable has an explicit expected feature count")
            else:
                reasons.append("callable has no streaming suitability declaration or feature count")
        elif self.predictor is not None and self.predictor.preprocessor is not None:
            suitable = explicit
            reasons.append("non-tabular checkpoint requires explicit streaming suitability metadata")
        else:
            reasons.append("unknown model semantics; independent real-time windows are not guaranteed")
        if self.expected_features is None and suitable:
            warnings.append("Feature count is inferred at runtime; shape changes will fail explicitly.")
        return ModelSuitability(
            suitable=suitable and not stateful,
            mode=mode,
            model_kind=kind,
            task=self.task,
            expected_features=self.expected_features,
            reasons=tuple(reasons),
            warnings=tuple(warnings),
        )

    def _model_input(self, data: Any) -> Any:
        if self.predictor is not None:
            if isinstance(data, list) and data and isinstance(data[0], Mapping):
                return pd.DataFrame(data)
            if isinstance(data, list):
                return np.asarray(data)
        return data

    def _validate_features(self, data: Any, count: int) -> None:
        if self.expected_features is None:
            return
        if self.predictor is not None and self.predictor.preprocessor is not None:
            return
        try:
            array = np.asarray(data)
        except (TypeError, ValueError):
            return
        if array.ndim >= 2 and array.shape[1] != self.expected_features:
            raise InferenceError(
                f"model expects {self.expected_features} features, received {array.shape[1]}"
            )
        if array.ndim == 1 and count == 1 and self.task != "signal":
            # A single flat vector is a valid one-row model input.
            if array.shape[0] != self.expected_features:
                raise InferenceError(
                    f"model expects {self.expected_features} features, received {array.shape[0]}"
                )

    def _supports_probabilities(self) -> bool:
        if not self.include_probabilities or self.task == "regression":
            return False
        if self.predictor is not None:
            declared = getattr(self.model, "supports_probability", None)
            if declared is not None:
                return bool(declared)
            return self.class_names is not None and callable(
                getattr(self.model, "predict_proba", None)
            )
        if hasattr(self.model, "predict"):
            declared = getattr(self.model, "supports_probability", None)
            if declared is not None:
                return bool(declared)
            return callable(getattr(self.model, "predict_proba", None))
        return False

    async def _predict(
        self, data: Any, count: int
    ) -> tuple[np.ndarray, np.ndarray | None, list[Any] | None]:
        self._validate_features(data, count)
        if self.predictor is not None:
            predictions = await invoke_callback(
                self.predictor.predict, data, threshold=self.threshold
            )
            probabilities = None
            if self._supports_probabilities():
                probabilities = await invoke_callback(self.predictor.predict_proba, data)
            return (
                _prediction_array(predictions, count),
                _probability_array(probabilities, count) if probabilities is not None else None,
                self.class_names,
            )
        if callable(getattr(self.model, "predict", None)):
            predict_kwargs: dict[str, Any] = {}
            if getattr(self.model, "model_kind", None) == "torch":
                predict_kwargs = {"device": self.device, "threshold": self.threshold}
            predictions = await invoke_callback(self.model.predict, data, **predict_kwargs)
            probabilities = None
            if self._supports_probabilities():
                probabilities = await invoke_callback(self.model.predict_proba, data)
            return (
                _prediction_array(predictions, count),
                _probability_array(probabilities, count) if probabilities is not None else None,
                self.class_names,
            )
        output = await invoke_callback(self.model, data)
        return self._callable_output(output, count)

    def _callable_output(
        self, output: Any, count: int
    ) -> tuple[np.ndarray, np.ndarray | None, list[Any] | None]:
        names = self.class_names
        if isinstance(output, Mapping):
            predictions = output.get("prediction", output.get("predictions", output.get("output")))
            if predictions is None:
                predictions = output.get("logits")
            if predictions is None:
                raise InferenceError("callable output mapping has no prediction")
            probabilities = output.get("probabilities", output.get("proba"))
            return (
                _prediction_array(predictions, count),
                _probability_array(probabilities, count) if probabilities is not None else None,
                names,
            )
        if isinstance(output, tuple) and len(output) == 2 and not isinstance(
            output[0], (str, bytes)
        ):
            first = _as_array(output[0])
            if first.ndim > 0 and len(first) == count:
                return (
                    _prediction_array(output[0], count),
                    _probability_array(output[1], count),
                    names,
                )
        array = _as_array(output)
        probabilities = None
        predictions = array
        looks_like_probabilities = (
            array.ndim == 2
            and array.shape[0] == count
            and array.dtype.kind in "biuf"
            and np.isfinite(array).all()
            and np.all(array >= 0)
            and np.all(array <= 1)
            and (
                array.shape[1] == 1
                or np.allclose(array.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6)
            )
        )
        if self.output_is_probabilities is True or (
            self.output_is_probabilities == "auto" and looks_like_probabilities
        ):
            if array.ndim != 2 or array.shape[0] != count:
                raise InferenceError("probability output must be a two-dimensional row-aligned array")
            probabilities = _probability_array(array, count)
            predictions = (
                np.argmax(probabilities, axis=1)
                if probabilities.shape[1] > 1
                else (probabilities[:, 0] >= self.threshold).astype(np.int64)
            )
        return _prediction_array(predictions, count), probabilities, names

    async def __call__(self, window: Window) -> list[StreamPrediction]:
        if not isinstance(window, Window):
            raise DataValidationError("streaming inference requires a Window")
        rows, _, _ = rows_from_data(window.data)
        output: list[StreamPrediction] = []
        for row_start in range(0, len(rows), self.batch_size):
            row_end = min(row_start + self.batch_size, len(rows))
            batch_window = window.slice(row_start, row_end)
            data = self._model_input(batch_window.data)
            started = time.perf_counter()
            predictions, probabilities, names = await self._predict(data, row_end - row_start)
            latency_ms = (time.perf_counter() - started) * 1000
            prediction_value: Any
            if len(predictions) == 1:
                prediction_value = predictions[0].item() if isinstance(predictions[0], np.generic) else predictions[0]
            else:
                prediction_value = json_safe(predictions.tolist())
            probability_value = None
            confidence = None
            if probabilities is not None:
                if probabilities.shape[1] == 1 and names is not None and len(names) == 2:
                    probabilities = np.column_stack([1 - probabilities[:, 0], probabilities[:, 0]])
                if names is not None and len(names) == probabilities.shape[1]:
                    probability_value = [
                        {str(name): float(row[column]) for column, name in enumerate(names)}
                        for row in probabilities
                    ]
                else:
                    probability_value = probabilities.tolist()
                confidence_value = probabilities.max(axis=1)
                confidence = (
                    float(confidence_value[0])
                    if len(confidence_value) == 1
                    else confidence_value.tolist()
                )
            output.append(
                StreamPrediction(
                    prediction=prediction_value,
                    probabilities=probability_value,
                    confidence=confidence,
                    window_index=window.index,
                    window_start_timestamp=window.start_timestamp,
                    window_end_timestamp=window.end_timestamp,
                    prediction_timestamp=time.time(),
                    start_sequence=window.start_sequence,
                    end_sequence=window.end_sequence,
                    window_size=window.size,
                    stride=self.stride,
                    row_start=row_start,
                    row_end=row_end,
                    inference_latency_ms=latency_ms,
                )
            )
        return output


__all__ = ["ModelSuitability", "StreamPrediction", "StreamingInference"]
