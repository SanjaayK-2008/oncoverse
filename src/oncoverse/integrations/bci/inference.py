"""General-purpose BCI inference bridge for OncoVerse and callable models.

The bridge makes no clinical or cancer-diagnosis assumptions. Users supply the
model, class names, processing policy, and interpretation appropriate to their
neuroscience or non-invasive research task.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ...core.exceptions import InferenceError
from .base import StreamChunk
from .processing import ProcessingConfig, SignalProcessor, WindowedData
from .recording import _json_safe


@dataclass(frozen=True)
class BCIPrediction:
    timestamp: float
    prediction: Any
    probabilities: np.ndarray | None = None
    confidence: float | None = None
    features: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def array_value(value: Any) -> Any:
            if value is None:
                return None
            array = np.asarray(value)
            return array.item() if array.ndim == 0 else array.tolist()

        return {
            "timestamp": self.timestamp,
            "prediction": array_value(self.prediction),
            "probabilities": array_value(self.probabilities),
            "confidence": self.confidence,
            "features": array_value(self.features),
            "metadata": dict(self.metadata),
        }


class PredictionLogger:
    """Append safe JSON-lines prediction records with optional size rotation."""

    def __init__(self, path: str | os.PathLike[str], *, max_bytes: int = 10 * 1024 * 1024) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        self.path = Path(path)
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def log(self, prediction: BCIPrediction) -> None:
        if not isinstance(prediction, BCIPrediction):
            raise TypeError("prediction must be a BCIPrediction")
        line = json.dumps(_json_safe(prediction.to_dict()), ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size + len(line.encode("utf-8")) > self.max_bytes:
                backup = self.path.with_name(self.path.name + ".1")
                if backup.exists():
                    backup.unlink()
                os.replace(self.path, backup)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def close(self) -> None:
        return None


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind == "O":
        return array
    return array


class BCIInferenceBridge:
    """Window/process raw EEG and run timestamped, bounded model inference."""

    def __init__(
        self,
        model: Any = None,
        *,
        checkpoint_path: str | os.PathLike[str] | None = None,
        predictor: Any = None,
        processor: SignalProcessor | ProcessingConfig | Mapping[str, Any] | None = None,
        input_mode: str = "auto",
        input_layout: str = "flat",
        class_names: Sequence[Any] | None = None,
        device: str = "cpu",
        output_kind: str = "auto",
        logits_to_probabilities: bool = False,
        output_buffer_size: int = 1000,
        max_pending_samples: int | None = None,
        log_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if predictor is not None and (model is not None or checkpoint_path is not None):
            raise ValueError("pass predictor alone, or model/checkpoint_path")
        if checkpoint_path is None and isinstance(model, (str, os.PathLike)):
            checkpoint_path, model = model, None
        self.predictor = predictor
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        checkpoint_metadata: dict[str, Any] = {}
        if predictor is not None:
            self.model = predictor
        elif checkpoint_path is not None:
            if model is None:
                from ...inference.predictor import Predictor

                try:
                    self.predictor = Predictor(checkpoint_path, device=device)
                except Exception as exc:
                    raise InferenceError(
                        f"could not load OncoVerse checkpoint {checkpoint_path}: {exc}. "
                        "For a state-dict-only torch checkpoint, also pass its model callable."
                    ) from exc
                self.model = self.predictor
            else:
                from ..deep import load_torch_checkpoint

                try:
                    checkpoint = load_torch_checkpoint(checkpoint_path, map_location=device)
                except Exception as exc:
                    raise InferenceError(f"could not load state-dict checkpoint {checkpoint_path}: {exc}") from exc
                target = getattr(model, "model", model)
                try:
                    target.load_state_dict(checkpoint["model_state"])
                except Exception as exc:
                    raise InferenceError(f"checkpoint weights do not match the supplied model: {exc}") from exc
                self.model = model
                checkpoint_metadata = dict(checkpoint.get("metadata", {}))
        elif isinstance(model, Mapping) and "model" in model:
            self.model = model["model"]
            checkpoint_metadata = dict(model)
        elif model is None:
            raise ValueError("model, predictor, or checkpoint_path is required")
        else:
            self.model = model
        if not callable(self.model) and not callable(getattr(self.model, "predict", None)):
            raise TypeError("model must be callable or expose predict(data)")
        if input_mode not in {"auto", "features", "raw"}:
            raise ValueError("input_mode must be 'auto', 'features', or 'raw'")
        if input_layout not in {"flat", "channels_first", "channels_last"}:
            raise ValueError("input_layout must be 'flat', 'channels_first', or 'channels_last'")
        if output_kind not in {"auto", "predictions", "probabilities", "logits"}:
            raise ValueError("output_kind must be auto, predictions, probabilities, or logits")
        if not isinstance(logits_to_probabilities, bool):
            raise TypeError("logits_to_probabilities must be boolean")
        if isinstance(output_buffer_size, bool) or not isinstance(output_buffer_size, int) or output_buffer_size < 1:
            raise ValueError("output_buffer_size must be a positive integer")
        if max_pending_samples is not None and (
            isinstance(max_pending_samples, bool) or not isinstance(max_pending_samples, int) or max_pending_samples < 1
        ):
            raise ValueError("max_pending_samples must be a positive integer or None")
        self.input_mode = input_mode
        self.input_layout = input_layout
        self.output_kind = output_kind
        self.logits_to_probabilities = logits_to_probabilities
        self.device = device
        if processor is None:
            self.processor = SignalProcessor(ProcessingConfig(
                baseline=False,
                rereference=None,
                normalize=None,
                extract_features=True,
                include_bandpower=True,
                window_seconds=1.0,
                stride_seconds=0.5,
            ))
        elif isinstance(processor, SignalProcessor):
            self.processor = processor
        else:
            self.processor = SignalProcessor(processor)
        window_seconds = self.processor.config.window_seconds
        window_samples = None if window_seconds is None else max(1, round(window_seconds * 256.0))
        self._explicit_max_pending = max_pending_samples
        self.max_pending_samples = int(max_pending_samples or max(1024, 4 * (window_samples or 256)))
        self.class_names = tuple(class_names) if class_names is not None else None
        if self.class_names is None:
            names = getattr(self.model, "class_names", None)
            if names is None:
                names = checkpoint_metadata.get("class_names")
            self.class_names = tuple(names) if names is not None else None
        self.logger = PredictionLogger(log_path) if log_path is not None else None
        self._outputs: deque[BCIPrediction] = deque(maxlen=output_buffer_size)
        self._pending: list[StreamChunk] = []
        self._pending_samples = 0
        self._last_prediction_timestamp = -math.inf
        self._torch_module = None
        if type(self.model).__module__.startswith("torch"):
            try:
                import torch
            except ImportError as exc:
                raise InferenceError("torch model inference requires PyTorch") from exc
            self._torch_module = self.model
            self.model.to(device)
        self._lock = threading.RLock()

    @property
    def predictions(self) -> tuple[BCIPrediction, ...]:
        with self._lock:
            return tuple(self._outputs)

    @property
    def pending_samples(self) -> int:
        return self._pending_samples

    def drain_predictions(self) -> list[BCIPrediction]:
        with self._lock:
            values = list(self._outputs)
            self._outputs.clear()
            return values

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()
            self._pending_samples = 0
            self._last_prediction_timestamp = -math.inf
            self._outputs.clear()

    def _inputs(self, windowed: WindowedData) -> np.ndarray:
        use_features = self.input_mode == "features" or (
            self.input_mode == "auto" and windowed.features is not None
        )
        if use_features:
            if windowed.features is None:
                raise InferenceError("feature input requested but feature extraction is disabled")
            return np.asarray(windowed.features, dtype=np.float32)
        windows = np.asarray(windowed.windows, dtype=np.float32)
        if self.input_layout == "channels_first":
            return windows
        if self.input_layout == "channels_last":
            return np.moveaxis(windows, 1, -1)
        return windows.reshape(len(windows), -1)

    def _call_model(self, inputs: np.ndarray) -> Any:
        if self.predictor is not None:
            predictions = np.asarray(self.predictor.predict(inputs))
            try:
                probabilities = self.predictor.predict_proba(inputs)
            except Exception:
                probabilities = None
            return {"prediction": predictions, "probabilities": None if probabilities is None else np.asarray(probabilities)}
        if callable(getattr(self.model, "predict", None)):
            predictions = np.asarray(self.model.predict(inputs))
            proba_method = getattr(self.model, "predict_proba", None)
            probabilities = None
            if callable(proba_method):
                try:
                    probabilities = np.asarray(proba_method(inputs))
                except Exception:
                    probabilities = None
            return {"prediction": predictions, "probabilities": probabilities}
        if self._torch_module is not None:
            import torch

            parameter = next(self._torch_module.parameters(), None)
            dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
            tensor = torch.as_tensor(inputs, dtype=dtype, device=parameter.device if parameter is not None else self.device)
            was_training = self._torch_module.training
            self._torch_module.eval()
            try:
                with torch.inference_mode():
                    return self._torch_module(tensor)
            finally:
                self._torch_module.train(was_training)
        return self.model(inputs)

    def _normalise_output(self, raw: Any, count: int) -> tuple[np.ndarray, np.ndarray | None]:
        prediction = None
        probabilities = None
        logits = None

        def first_value(source: Any, names: tuple[str, ...]) -> Any:
            for name in names:
                value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
                if value is not None:
                    return value
            return None

        if isinstance(raw, Mapping) or any(hasattr(raw, name) for name in ("prediction", "predictions", "probabilities", "logits")):
            probabilities = first_value(raw, ("probabilities", "probability", "proba"))
            prediction = first_value(raw, ("predictions", "prediction", "labels"))
            logits = first_value(raw, ("logits",))
        elif isinstance(raw, tuple) and len(raw) == 2:
            prediction, probabilities = raw
        else:
            prediction = raw

        prediction = None if prediction is None else _numpy(prediction)
        probabilities = None if probabilities is None else _numpy(probabilities)
        logits = None if logits is None else _numpy(logits)
        explicit_logits = logits is not None
        if prediction is None and logits is not None:
            prediction = logits
        if prediction is None and probabilities is not None:
            if probabilities.ndim > 1 and probabilities.shape[-1] > 1:
                prediction = probabilities.argmax(axis=-1)
            else:
                prediction = (probabilities.reshape(-1) >= 0.5).astype(int)
        if explicit_logits and self.output_kind != "logits":
            if logits.ndim > 1:
                prediction = logits.argmax(axis=-1)
            elif logits.size == count:
                prediction = (logits >= 0).astype(int)
        if prediction is None:
            raise InferenceError("model output does not contain predictions")

        if probabilities is not None:
            if probabilities.ndim == 0:
                probabilities = probabilities.reshape(1, 1)
            elif probabilities.ndim == 1:
                if probabilities.size == count:
                    positive = probabilities.astype(np.float64)
                    probabilities = np.column_stack([1.0 - positive, positive])
                elif count == 1:
                    probabilities = probabilities.reshape(1, -1)
                else:
                    probabilities = probabilities.reshape(count, -1)
            if probabilities.shape[0] != count:
                raise InferenceError("model probabilities do not align with windows")

        # Raw array outputs that are recognisably class probabilities should
        # produce class predictions rather than exposing probability vectors as
        # labels. One-dimensional 0/1 arrays remain ambiguous and are treated as
        # labels unless probability output was explicitly requested.
        if probabilities is None and prediction.ndim == 2 and prediction.shape[0] == count and np.issubdtype(prediction.dtype, np.number):
            values = prediction.astype(np.float64)
            is_probability = (
                np.isfinite(values).all()
                and np.all(values >= -1e-8)
                and np.all(values <= 1 + 1e-8)
                and np.allclose(values.sum(axis=-1), 1.0, atol=1e-5)
            )
            if is_probability:
                probabilities = values
                prediction = values.argmax(axis=-1)
        elif probabilities is None and prediction.ndim == 1 and prediction.size == count and np.issubdtype(prediction.dtype, np.number):
            values = prediction.astype(np.float64)
            fractional = np.any((values > 0) & (values < 1))
            if fractional and np.all((values >= 0) & (values <= 1)):
                probabilities = np.column_stack([1.0 - values, values])
                prediction = (values >= 0.5).astype(int)
            elif self.output_kind == "probabilities":
                positive = np.clip(values, 0.0, 1.0)
                probabilities = np.column_stack([1.0 - positive, positive])
                prediction = (positive >= 0.5).astype(int)

        if prediction.ndim == 0:
            prediction = prediction.reshape(1)
        if len(prediction) != count:
            raise InferenceError(f"model returned {len(prediction)} predictions for {count} windows")

        # Logits are decoded when probabilities or confidence are requested.
        if probabilities is None and self.logits_to_probabilities and self.output_kind != "predictions":
            output_values = logits if explicit_logits else prediction
            values = np.asarray(output_values, dtype=np.float64) if np.issubdtype(np.asarray(output_values).dtype, np.number) else None
            one_dimensional_logits = values is not None and values.ndim == 1 and (
                explicit_logits
                or self.output_kind == "logits"
                or np.any(values != np.round(values))
            )
            if values is not None and (one_dimensional_logits or values.ndim == 2):
                if values.ndim == 1 or values.shape[-1] == 1:
                    positive = 1.0 / (1.0 + np.exp(-np.clip(values.reshape(-1), -60, 60)))
                    probabilities = np.column_stack([1.0 - positive, positive])
                    if self.output_kind != "logits":
                        prediction = (positive >= 0.5).astype(int)
                elif values.shape[0] == count:
                    shifted = values - values.max(axis=-1, keepdims=True)
                    exponentials = np.exp(shifted)
                    probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)
                    if self.output_kind != "logits":
                        prediction = probabilities.argmax(axis=-1)

        if probabilities is None and self.output_kind == "probabilities":
            probabilities = np.asarray(prediction)
        if probabilities is None and self.output_kind == "auto" and prediction.ndim >= 1 and np.issubdtype(prediction.dtype, np.number):
            values = np.asarray(prediction, dtype=np.float64)
            if values.ndim == 1:
                candidate = np.column_stack([1.0 - values, values])
            else:
                candidate = values
            if np.all(candidate >= -1e-8) and np.all(candidate <= 1 + 1e-8) and np.allclose(candidate.sum(axis=-1), 1.0, atol=1e-5):
                probabilities = candidate
        if self.output_kind == "predictions":
            probabilities = None
        if probabilities is not None:
            probabilities = np.asarray(probabilities)
            if probabilities.ndim == 0:
                probabilities = probabilities.reshape(1, 1)
            elif probabilities.ndim == 1:
                positive = probabilities.astype(np.float64)
                probabilities = np.column_stack([1.0 - positive, positive])
            if probabilities.shape[0] != count:
                raise InferenceError("model probabilities do not align with windows")
            if not np.isfinite(probabilities).all():
                raise InferenceError("model returned non-finite probabilities")
            if probabilities.shape[-1] > 1 and not np.allclose(probabilities.sum(axis=-1), 1.0, atol=1e-4):
                if self.output_kind != "logits":
                    raise InferenceError("model probabilities must sum to one")
        return np.asarray(prediction), probabilities

    def _predict_windows(self, windowed: WindowedData) -> list[BCIPrediction]:
        if not len(windowed):
            return []
        inputs = self._inputs(windowed)
        try:
            raw = self._call_model(inputs)
            predictions, probabilities = self._normalise_output(raw, len(windowed))
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(f"BCI model inference failed: {exc}") from exc
        results = []
        for index, timestamp in enumerate(windowed.timestamps):
            timestamp = float(timestamp)
            probability = None if probabilities is None else np.array(probabilities[index], copy=True)
            confidence = None
            if probability is not None and probability.size:
                confidence = float(np.max(probability))
                if not 0 <= confidence <= 1 + 1e-6:
                    confidence = None
            prediction = predictions[index]
            if isinstance(prediction, np.ndarray) and prediction.ndim == 0:
                prediction = prediction.item()
            elif isinstance(prediction, np.generic):
                prediction = prediction.item()
            class_name = None
            if self.class_names:
                if np.isscalar(prediction) and prediction in self.class_names:
                    class_name = prediction
                elif np.isscalar(prediction):
                    try:
                        class_index = int(prediction)
                        if 0 <= class_index < len(self.class_names):
                            class_name = self.class_names[class_index]
                    except (TypeError, ValueError):
                        pass
            metadata = {
                "window_start": int(windowed.starts[index]),
                "window_stop": int(windowed.stops[index]),
                "sampling_rate": windowed.sampling_rate,
                "channels": list(windowed.channel_names),
                "model": type(self.model).__name__,
                "input_mode": self.input_mode,
            }
            if self.class_names is not None:
                metadata["class_names"] = list(self.class_names)
            if class_name is not None:
                metadata["class_name"] = class_name
            result = BCIPrediction(
                timestamp=timestamp,
                prediction=prediction,
                probabilities=probability,
                confidence=confidence,
                features=None if windowed.features is None else np.array(windowed.features[index], copy=True),
                metadata=metadata,
            )
            with self._lock:
                self._outputs.append(result)
            if self.logger is not None:
                self.logger.log(result)
            results.append(result)
        if len(windowed.timestamps):
            self._last_prediction_timestamp = max(self._last_prediction_timestamp, float(np.max(windowed.timestamps)))
        return results

    def predict(
        self,
        data: StreamChunk | WindowedData | np.ndarray,
        *,
        sampling_rate: float | None = None,
        timestamps: np.ndarray | None = None,
        channel_names: Sequence[str] | None = None,
    ) -> list[BCIPrediction]:
        if isinstance(data, WindowedData):
            windowed = data
        else:
            windowed = self.processor.windows(
                data, sampling_rate=sampling_rate, timestamps=timestamps, channel_names=channel_names,
            )
        return self._predict_windows(windowed)

    __call__ = predict

    def _append_pending(self, chunk: StreamChunk) -> None:
        if self._explicit_max_pending is None:
            window_seconds = self.processor.config.window_seconds
            if window_seconds is None:
                self.max_pending_samples = max(1024, 4 * round(chunk.sampling_rate))
            else:
                self.max_pending_samples = max(1024, math.ceil(4 * window_seconds * chunk.sampling_rate))
        self._pending.append(chunk.copy())
        self._pending_samples += chunk.n_samples
        while self._pending_samples > self.max_pending_samples and len(self._pending) > 1:
            removed = self._pending.pop(0)
            self._pending_samples -= removed.n_samples
        if self._pending_samples > self.max_pending_samples:
            chunk = self._pending[0]
            start = chunk.n_samples - self.max_pending_samples
            timestamp = chunk.timestamps[start]
            self._pending[0] = replace(
                chunk,
                samples=chunk.samples[start:],
                timestamps=chunk.timestamps[start:],
                events=tuple(event for event in chunk.events if event.timestamp >= timestamp),
                metadata={**dict(chunk.metadata), "inference_buffer_truncated": True},
            )
            self._pending_samples = self.max_pending_samples

    def consume(self, chunk: StreamChunk) -> list[BCIPrediction]:
        """Incrementally infer from one chunk using bounded pending storage."""
        if not isinstance(chunk, StreamChunk):
            raise TypeError("chunk must be a StreamChunk")
        self._append_pending(chunk)
        from .stream import concatenate_chunks

        try:
            samples, timestamps, _ = concatenate_chunks(self._pending)
        except ValueError as exc:
            raise InferenceError(f"inconsistent inference stream chunks: {exc}") from exc
        merged = StreamChunk(
            samples,
            self._pending[0].sampling_rate,
            timestamps,
            self._pending[0].channel_names,
            self._pending[0].units,
            metadata={"incremental": True},
        )
        try:
            windowed = self.processor.windows(merged)
        except ValueError as exc:
            # A short pending buffer cannot fill a window yet; retain it until
            # more samples arrive rather than fabricating or padding data.
            if "window" in str(exc).lower() and self._pending_samples < self.max_pending_samples:
                return []
            raise InferenceError(f"BCI preprocessing failed: {exc}") from exc
        if not len(windowed):
            return []
        keep = windowed.timestamps > self._last_prediction_timestamp + 1e-12
        windowed = WindowedData(
            windows=windowed.windows[keep],
            starts=windowed.starts[keep],
            stops=windowed.stops[keep],
            timestamps=windowed.timestamps[keep],
            sampling_rate=windowed.sampling_rate,
            channel_names=windowed.channel_names,
            features=None if windowed.features is None else windowed.features[keep],
            feature_names=windowed.feature_names,
            artifacts=None if windowed.artifacts is None else windowed.artifacts[keep],
            metadata=windowed.metadata,
        )
        return self._predict_windows(windowed)

    def predict_stream(self, chunks: Iterable[StreamChunk]) -> Iterator[BCIPrediction]:
        for chunk in chunks:
            yield from self.consume(chunk)
        yield from self.flush()

    def flush(self) -> list[BCIPrediction]:
        """Infer any remaining complete windows, then release pending samples."""
        if not self._pending:
            return []
        from .stream import concatenate_chunks

        try:
            samples, timestamps, _ = concatenate_chunks(self._pending)
            merged = StreamChunk(
                samples, self._pending[0].sampling_rate, timestamps,
                self._pending[0].channel_names, self._pending[0].units,
            )
            try:
                windowed = self.processor.windows(merged)
            except ValueError as exc:
                if "window" in str(exc).lower():
                    return []
                raise InferenceError(f"BCI preprocessing failed: {exc}") from exc
            keep = windowed.timestamps > self._last_prediction_timestamp + 1e-12
            if not np.any(keep):
                return []
            filtered = WindowedData(
                windowed.windows[keep], windowed.starts[keep], windowed.stops[keep],
                windowed.timestamps[keep], windowed.sampling_rate, windowed.channel_names,
                None if windowed.features is None else windowed.features[keep],
                windowed.feature_names,
                None if windowed.artifacts is None else windowed.artifacts[keep],
                windowed.metadata,
            )
            return self._predict_windows(filtered)
        finally:
            self._pending.clear()
            self._pending_samples = 0

    def close(self) -> None:
        if self.logger is not None:
            self.logger.close()
        self._pending.clear()
        self._pending_samples = 0

    def __enter__(self) -> "BCIInferenceBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


# Descriptive aliases for applications that refer to BCI models as decoders.
BCIDecoder = BCIInferenceBridge
EEGInferenceBridge = BCIInferenceBridge


def infer_from_checkpoint(
    checkpoint_path: str | os.PathLike[str],
    data: StreamChunk | np.ndarray,
    *,
    model: Any = None,
    **kwargs: Any,
) -> list[BCIPrediction]:
    bridge = BCIInferenceBridge(model=model, checkpoint_path=checkpoint_path, **kwargs)
    try:
        return bridge.predict(data)
    finally:
        bridge.close()


__all__ = [
    "BCIDecoder", "BCIInferenceBridge", "BCIPrediction", "EEGInferenceBridge",
    "PredictionLogger", "infer_from_checkpoint",
]
