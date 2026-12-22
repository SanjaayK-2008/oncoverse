"""Time-series/EEG modality datasets backed by validated SignalArray objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from ...core.exceptions import DataValidationError, DependencyError
from ..signals import FeatureSet, SignalArray, WindowBatch, extract_bandpower, extract_features, sliding_windows
from .base import ModalityDataset


def _signal_from_array(
    values: Any,
    *,
    sampling_rate: float,
    channel_names: Sequence[str] | None,
    timestamps: Any = None,
    channel_axis: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> SignalArray:
    raw = np.asarray(values)
    if raw.ndim not in (1, 2):
        raise DataValidationError("each time-series sample must be one- or two-dimensional")
    if raw.ndim == 1:
        canonical = raw[None, :]
    else:
        if channel_axis not in (0, 1):
            raise DataValidationError("channel_axis must be 0 or 1")
        canonical = raw if channel_axis == 0 else raw.T
    return SignalArray(
        canonical,
        sampling_rate=sampling_rate,
        channel_names=channel_names,
        timestamps=timestamps,
        metadata=metadata,
    )


class TimeSeriesDataset(ModalityDataset):
    """Collection of independent channel-first signals with shared sampling metadata.

    A 1D/2D array is one sample. A 3D array is interpreted as
    ``(samples, channels, time)`` by default; set ``channel_axis=2`` for
    ``(samples, time, channels)``. Native input is retained unchanged.
    """

    modality = "timeseries"

    def __init__(
        self,
        data: Any,
        sampling_rate: float | None = None,
        *,
        channel_names: Sequence[str] | None = None,
        timestamps: Any = None,
        channel_axis: int | None = None,
        transform: Any = None,
        return_tensor: bool = False,
        return_signal: bool = False,
        return_metadata: bool = False,
        metadata: Any = None,
        sample_ids: Any = None,
        subject_ids: Any = None,
        session_ids: Any = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        if transform is not None and not callable(transform):
            raise DataValidationError("transform must be callable or None")
        for name, value in (("return_tensor", return_tensor), ("return_signal", return_signal), ("return_metadata", return_metadata)):
            if not isinstance(value, (bool, np.bool_)):
                raise DataValidationError(f"{name} must be boolean")
        signals: list[SignalArray] = []
        rates: list[float] = []
        if isinstance(data, SignalArray):
            if sampling_rate is not None and float(sampling_rate) != data.sampling_rate:
                raise DataValidationError("sampling_rate disagrees with SignalArray metadata")
            if timestamps is not None and not np.array_equal(np.asarray(timestamps), data.timestamps):
                raise DataValidationError("timestamps disagree with SignalArray metadata")
            signals = [data]
            rates = [data.sampling_rate]
        elif isinstance(data, (list, tuple)) and data and all(isinstance(item, SignalArray) for item in data):
            if sampling_rate is not None and any(float(sampling_rate) != item.sampling_rate for item in data):
                raise DataValidationError("all SignalArray objects must share one sampling_rate")
            if timestamps is not None:
                raise DataValidationError("timestamps must be stored on each SignalArray when using a sequence of signals")
            signals = list(data)
            rates = [item.sampling_rate for item in signals]
        else:
            if sampling_rate is None:
                raise DataValidationError("sampling_rate is required for raw time-series arrays")
            rate = float(sampling_rate)
            if not np.isfinite(rate) or rate <= 0:
                raise DataValidationError("sampling_rate must be positive and finite")
            array_axis = 0 if channel_axis is None else channel_axis
            if isinstance(data, np.ndarray) and data.ndim == 3:
                selected_axis = 1 if channel_axis is None else channel_axis
                if selected_axis == 0:
                    raise DataValidationError("channel_axis cannot be the sample axis of a 3D time-series array")
                axis = 1 if selected_axis == 1 else 2 if selected_axis == 2 else selected_axis
                if axis not in (1, 2):
                    raise DataValidationError("channel_axis must be 1 or 2 for a 3D time-series array")
                canonical = np.moveaxis(data, axis, 1)
                raw_timestamps = None
                if timestamps is not None:
                    timestamp_array = np.asarray(timestamps)
                    if timestamp_array.shape != (data.shape[0], canonical.shape[-1]):
                        raise DataValidationError("timestamps for batched signals must have shape (samples, time)")
                    raw_timestamps = timestamp_array
                for index in range(canonical.shape[0]):
                    signals.append(_signal_from_array(
                        canonical[index],
                        sampling_rate=rate,
                        channel_names=channel_names,
                        timestamps=None if raw_timestamps is None else raw_timestamps[index],
                        channel_axis=0,
                    ))
            elif isinstance(data, (list, tuple)):
                if timestamps is not None:
                    timestamp_values = list(timestamps)
                    if len(timestamp_values) != len(data):
                        raise DataValidationError("timestamps must align with time-series samples")
                else:
                    timestamp_values = [None] * len(data)
                for index, values in enumerate(data):
                    signals.append(_signal_from_array(
                        values,
                        sampling_rate=rate,
                        channel_names=channel_names,
                        timestamps=timestamp_values[index],
                        channel_axis=array_axis,
                    ))
            else:
                signals = [_signal_from_array(
                    data,
                    sampling_rate=rate,
                    channel_names=channel_names,
                    timestamps=timestamps,
                    channel_axis=array_axis,
                )]
            rates = [rate] * len(signals)
        if not signals:
            raise DataValidationError("time-series dataset must contain at least one signal")
        if len(set(rates)) != 1:
            raise DataValidationError("all time-series samples must share one sampling_rate")
        expected_names = tuple(signals[0].channel_names)
        if channel_names is not None and tuple(channel_names) != expected_names:
            raise DataValidationError("channel_names disagree with SignalArray metadata")
        if any(tuple(signal.channel_names) != expected_names for signal in signals):
            raise DataValidationError("all time-series samples must have the same ordered channel names")
        self.signals = tuple(signals)
        self.sampling_rate = float(rates[0])
        self.channel_names = expected_names
        self.transform = transform
        self.return_tensor = bool(return_tensor)
        self.return_signal = bool(return_signal)
        self.return_metadata = bool(return_metadata)
        super().__init__(
            data,
            n_samples=len(signals),
            metadata=metadata,
            sample_ids=sample_ids,
            subject_ids=subject_ids,
            session_ids=session_ids,
            attrs=attrs,
            use_metadata_index=True,
        )

    def __getitem__(self, index: int) -> Any:
        if not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)):
            raise TypeError("dataset indices must be integers")
        normalized = int(index)
        if normalized < 0:
            normalized += len(self)
        if not 0 <= normalized < len(self):
            raise IndexError("dataset index out of range")
        signal = self.signals[normalized]
        if self.transform is not None:
            try:
                transformed = self.transform(signal)
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"time-series transform failed: {exc}") from exc
            if isinstance(transformed, SignalArray):
                signal = transformed
            else:
                transformed_values = np.asarray(transformed)
                transformed_timestamps = signal.timestamps
                if transformed_timestamps is not None and transformed_values.ndim in (1, 2):
                    time_length = transformed_values.shape[0] if transformed_values.ndim == 1 else transformed_values.shape[-1]
                    if time_length != len(transformed_timestamps):
                        transformed_timestamps = None
                signal = _signal_from_array(
                    transformed,
                    sampling_rate=signal.sampling_rate,
                    channel_names=signal.channel_names,
                    timestamps=transformed_timestamps,
                    channel_axis=0,
                    metadata=signal.metadata,
                )
        if self.return_signal:
            value: Any = signal
        elif self.return_tensor:
            try:
                import torch
            except ImportError as exc:
                raise DependencyError("PyTorch is required for tensor time-series output") from exc
            value = torch.as_tensor(signal.values.copy(), dtype=torch.float32)
        else:
            value = signal.values.copy()
        if self.return_metadata:
            return {
                "signal": value,
                "sample_id": self.sample_ids[normalized],
                "subject_id": None if self.subject_ids is None else self.subject_ids[normalized],
                "session_id": None if self.session_ids is None else self.session_ids[normalized],
                "sampling_rate": signal.sampling_rate,
                "channel_names": tuple(signal.channel_names),
                "metadata": self.metadata.iloc[normalized].to_dict(),
            }
        return value

    def features(self, **kwargs: Any) -> list[FeatureSet]:
        return [extract_features(signal, **kwargs) for signal in self.signals]

    def bandpower(self, **kwargs: Any) -> list[Any]:
        return [extract_bandpower(signal, **kwargs) for signal in self.signals]

    def windowed(self, window_size: int, stride: int | None = None) -> TimeSeriesDataset:
        """Create non-overlapping/overlapping windows with explicit sample coordinates."""
        window_signals: list[SignalArray] = []
        rows: list[dict[str, Any]] = []
        sample_ids: list[str] = []
        subject_ids: list[Any] = []
        session_ids: list[Any] = []
        for sample_index, signal in enumerate(self.signals):
            batch = sliding_windows(signal, window_size, stride)
            if not isinstance(batch, WindowBatch):
                raise DataValidationError("window metadata is unavailable")
            for window_index, (start, stop) in enumerate(zip(batch.starts, batch.stops)):
                metadata = dict(signal.metadata)
                metadata["window"] = {"start_sample": int(start), "stop_sample": int(stop), "source_index": window_index}
                window_signals.append(SignalArray(
                    batch.windows[window_index],
                    sampling_rate=self.sampling_rate,
                    channel_names=self.channel_names,
                    timestamps=None if signal.timestamps is None else signal.timestamps[int(start):int(stop)],
                    metadata=metadata,
                ))
                row = self.metadata.iloc[sample_index].to_dict()
                row.update({"window_index": window_index, "start_sample": int(start), "stop_sample": int(stop)})
                window_id = f"{self.sample_ids[sample_index]}__window_{window_index}"
                row["sample_id"] = window_id
                rows.append(row)
                sample_ids.append(window_id)
                if self.subject_ids is not None:
                    subject_ids.append(self.subject_ids[sample_index])
                if self.session_ids is not None:
                    session_ids.append(self.session_ids[sample_index])
        return TimeSeriesDataset(
            tuple(window_signals),
            channel_names=self.channel_names,
            metadata=pd.DataFrame(rows),
            sample_ids=sample_ids,
            subject_ids=None if self.subject_ids is None else subject_ids,
            session_ids=None if self.session_ids is None else session_ids,
            attrs={**self.attrs, "windowed_from": len(self), "window_size": window_size, "stride": stride},
        )


__all__ = ["TimeSeriesDataset"]
