"""Validated, stateless utilities for uniformly sampled scientific signals.

Arrays use ``(channels, samples)`` by default. One-dimensional input is treated as
one channel and two-dimensional input can use ``channel_axis=1`` for
``(samples, channels)`` data. Functions return NumPy arrays unless their input is
a :class:`SignalArray`, in which case a metadata-preserving wrapper is returned.
Filtering is zero-phase by default for offline analysis; ``causal=True`` selects
an explicitly causal filter.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
import operator
from typing import Any

import numpy as np

from ..core.exceptions import DataValidationError, DependencyError
from ..core.validation import as_float_array


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise DataValidationError(f"{name} must be an integer")
    try:
        normalized = operator.index(value)
    except TypeError as exc:
        raise DataValidationError(f"{name} must be an integer") from exc
    if normalized < minimum:
        raise DataValidationError(f"{name} must be at least {minimum}")
    return int(normalized)


def _number(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DataValidationError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result):
        raise DataValidationError(f"{name} must be a finite real number")
    if positive and result <= 0:
        raise DataValidationError(f"{name} must be positive")
    if nonnegative and result < 0:
        raise DataValidationError(f"{name} must be non-negative")
    return result


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise DataValidationError(f"{name} must be boolean")
    return bool(value)


def _metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise DataValidationError("metadata must be a mapping or None")
    return dict(metadata)


def _array(data: Any, *, name: str = "signal", allow_nan: bool = False) -> np.ndarray:
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        data = data.detach().cpu().numpy()
    elif hasattr(data, "to_numpy"):
        data = data.to_numpy()
    try:
        return as_float_array(data, name=name, ndim=(1, 2), allow_nan=allow_nan, allow_inf=False)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(str(exc)) from exc


def _axis(channel_axis: Any, ndim: int) -> int:
    if ndim == 1:
        if channel_axis not in (0, -1):
            raise DataValidationError("channel_axis must be 0 or -1 for one-dimensional input")
        return 0
    axis = _integer(channel_axis, "channel_axis")
    if axis not in (0, 1):
        raise DataValidationError("channel_axis must be 0 or 1 for two-dimensional input")
    return axis


def _canonical(data: Any, channel_axis: int = 0, *, allow_nan: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
    is_signal = isinstance(data, SignalArray)
    raw = data.values if is_signal else _array(data, allow_nan=allow_nan)
    axis = _axis(channel_axis, raw.ndim)
    if is_signal and axis != 0:
        raise DataValidationError("SignalArray values are channel-first; channel_axis must be 0")
    values = raw[None, :] if raw.ndim == 1 else np.moveaxis(raw, axis, 0)
    return np.array(values, dtype=np.float64, copy=True), raw, axis


def _restore(
    values: np.ndarray,
    original: np.ndarray,
    channel_axis: int,
    *,
    signal: SignalArray | None = None,
    channel_names: Sequence[str] | None = None,
    timestamps: np.ndarray | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> np.ndarray | SignalArray:
    if signal is not None:
        return SignalArray(
            values=values,
            sampling_rate=signal.sampling_rate,
            channel_names=tuple(channel_names or signal.channel_names),
            timestamps=timestamps if timestamps is not None else signal.timestamps,
            metadata={**signal.metadata, **_metadata(metadata)},
        )
    if original.ndim == 1:
        return np.array(values[0], copy=True)
    restored = values if channel_axis == 0 else np.moveaxis(values, 0, -1)
    return np.array(restored, copy=True)


def _names(count: int, names: Sequence[str] | None) -> tuple[str, ...]:
    if names is None:
        return tuple(f"channel_{index}" for index in range(count))
    if isinstance(names, str):
        raise DataValidationError("channel_names must be a sequence of names, not a string")
    result = tuple(str(name) for name in names)
    if len(result) != count or any(not name for name in result) or len(set(result)) != count:
        raise DataValidationError("channel_names must contain one unique non-empty name per channel")
    return result


def _timestamps(values: Any, n_samples: int) -> np.ndarray | None:
    if values is None:
        return None
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("timestamps must be a finite numeric vector") from exc
    if result.ndim != 1 or len(result) != n_samples or not np.isfinite(result).all():
        raise DataValidationError("timestamps must contain one finite value per sample")
    if len(result) > 1 and not np.all(np.diff(result) > 0):
        raise DataValidationError("timestamps must be strictly increasing")
    return np.array(result, copy=True)


@dataclass(frozen=True)
class SignalArray:
    """Channel-first signal data with sampling and provenance metadata."""

    values: np.ndarray
    sampling_rate: float
    channel_names: Sequence[str] | None = None
    timestamps: np.ndarray | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        rate = _number(self.sampling_rate, "sampling_rate", positive=True)
        values = _array(self.values, name="signal values")
        if values.ndim == 1:
            values = values[None, :]
        if values.shape[1] < 1:
            raise DataValidationError("signal values must not be empty")
        names = _names(values.shape[0], self.channel_names)
        object.__setattr__(self, "values", np.array(values, dtype=np.float64, copy=True))
        object.__setattr__(self, "sampling_rate", rate)
        object.__setattr__(self, "channel_names", names)
        object.__setattr__(self, "timestamps", _timestamps(self.timestamps, values.shape[1]))
        object.__setattr__(self, "metadata", _metadata(self.metadata))

    @property
    def n_channels(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.values.shape[1])

    @property
    def duration(self) -> float:
        return float((self.n_samples - 1) / self.sampling_rate)

    @property
    def time(self) -> np.ndarray:
        if self.timestamps is not None:
            return self.timestamps.copy()
        return np.arange(self.n_samples, dtype=np.float64) / self.sampling_rate

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        values = np.asarray(self.values, dtype=dtype)
        return values.copy() if copy else values

    def window(self, start: int = 0, stop: int | None = None, *, window_size: int | None = None) -> SignalArray:
        return window_signal(self, start, stop, window_size=window_size)

    def features(self, **kwargs: Any) -> FeatureSet:
        return extract_features(self, **kwargs)


@dataclass(frozen=True)
class WindowBatch:
    """Sliding windows and their sample-coordinate metadata."""

    windows: np.ndarray
    starts: np.ndarray
    stops: np.ndarray
    sampling_rate: float
    channel_names: Sequence[str]
    metadata: Mapping[str, Any]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        values = np.asarray(self.windows, dtype=dtype)
        return values.copy() if copy else values

    def __len__(self) -> int:
        return int(len(self.starts))


@dataclass(frozen=True)
class MissingDataReport:
    n_samples: int
    total_missing: int
    per_channel: tuple[int, ...]
    missing_indices: tuple[int, ...]
    affected_channels: tuple[int, ...]


@dataclass(frozen=True)
class TimestampAlignmentReport:
    n_source_samples: int
    n_target_samples: int
    method: str
    source_start: float
    source_stop: float
    target_start: float
    target_stop: float
    extrapolated_samples: int


@dataclass(frozen=True)
class BandpowerResult(Mapping[str, np.ndarray]):
    """Band powers with the PSD and channel metadata used to compute them."""

    power: Mapping[str, np.ndarray]
    frequencies: np.ndarray
    psd: np.ndarray
    sampling_rate: float
    channel_names: Sequence[str]
    metadata: Mapping[str, Any]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.power[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.power)

    def __len__(self) -> int:
        return len(self.power)


@dataclass(frozen=True)
class FeatureSet:
    """Feature matrix with stable feature and channel names."""

    values: np.ndarray
    feature_names: Sequence[str]
    channel_names: Sequence[str]
    sampling_rate: float | None
    metadata: Mapping[str, Any]

    def __getitem__(self, key: str | int) -> np.ndarray:
        if isinstance(key, str):
            return self.values[:, self.feature_names.index(key)]
        return self.values[key]

    def as_dict(self) -> dict[str, np.ndarray]:
        return {name: self.values[:, index].copy() for index, name in enumerate(self.feature_names)}


def window_signal(
    data: Any,
    start: int = 0,
    stop: int | None = None,
    *,
    window_size: int | None = None,
    channel_axis: int = 0,
) -> np.ndarray | SignalArray:
    """Extract a half-open sample window ``[start, stop)``.

    ``stop`` may be omitted when ``window_size`` is supplied. Input data are never
    modified and a ``SignalArray`` retains its channel, timestamp, and metadata.
    """
    values, original, axis = _canonical(data, channel_axis)
    n_samples = values.shape[1]
    first = _integer(start, "start")
    if stop is None:
        if window_size is None:
            raise DataValidationError("supply stop or window_size")
        size = _integer(window_size, "window_size", 1)
        last = first + size
    else:
        if window_size is not None:
            raise DataValidationError("supply stop or window_size, not both")
        last = _integer(stop, "stop", 1)
    if first >= last or last > n_samples:
        raise DataValidationError(f"window [{first}, {last}) is outside a signal with {n_samples} samples")
    selected = np.array(values[:, first:last], copy=True)
    signal = data if isinstance(data, SignalArray) else None
    timestamps = None if signal is None or signal.timestamps is None else signal.timestamps[first:last]
    return _restore(
        selected,
        original,
        axis,
        signal=signal,
        timestamps=timestamps,
        metadata={"window": {"start": first, "stop": last}},
    )


def sliding_windows(
    data: Any,
    window_size: int | None = None,
    stride: int | None = None,
    *,
    sampling_rate: float | None = None,
    window_seconds: float | None = None,
    stride_seconds: float | None = None,
    channel_axis: int = 0,
    return_metadata: bool = False,
) -> np.ndarray | WindowBatch:
    """Return complete, non-padded sliding windows.

    Window and stride can be integer sample counts or durations in seconds. The
    final incomplete window is never silently padded or dropped from metadata.
    """
    values, original, axis = _canonical(data, channel_axis)
    signal = data if isinstance(data, SignalArray) else None
    rate = signal.sampling_rate if signal is not None else sampling_rate
    if rate is not None:
        rate = _number(rate, "sampling_rate", positive=True)
    if (window_size is None) == (window_seconds is None):
        raise DataValidationError("supply exactly one of window_size or window_seconds")
    if window_seconds is not None:
        if rate is None:
            raise DataValidationError("sampling_rate is required with window_seconds")
        seconds = _number(window_seconds, "window_seconds", positive=True)
        size = _integer(round(seconds * rate), "window size in samples", 1)
    else:
        size = _integer(window_size, "window_size", 1)
    if (stride is None) == (stride_seconds is None):
        if stride is None and stride_seconds is None:
            step = size
        else:
            raise DataValidationError("supply only one of stride or stride_seconds")
    elif stride_seconds is not None:
        if rate is None:
            raise DataValidationError("sampling_rate is required with stride_seconds")
        seconds = _number(stride_seconds, "stride_seconds", positive=True)
        step = _integer(round(seconds * rate), "stride in samples", 1)
    else:
        step = _integer(stride, "stride", 1)
    n_samples = values.shape[1]
    if size > n_samples:
        raise DataValidationError(f"window_size {size} exceeds signal length {n_samples}")
    starts = np.arange(0, n_samples - size + 1, step, dtype=np.int64)
    stops = starts + size
    canonical = np.stack([values[:, int(start):int(stop)] for start, stop in zip(starts, stops)], axis=0)
    if original.ndim == 1:
        windows = canonical[:, 0, :]
    elif axis == 1:
        windows = np.moveaxis(canonical, 1, -1)
    else:
        windows = canonical
    if signal is not None or _boolean(return_metadata, "return_metadata"):
        if rate is None:
            raise DataValidationError("sampling_rate is required when returning window metadata")
        return WindowBatch(
            windows=np.array(windows, copy=True),
            starts=starts,
            stops=stops,
            sampling_rate=float(rate),
            channel_names=signal.channel_names if signal is not None else _names(values.shape[0], None),
            metadata={**(signal.metadata if signal is not None else {}), "window_size": size, "stride": step},
        )
    return np.array(windows, copy=True)


def segment_signal(
    data: Any,
    segments: Sequence[Sequence[int]] | None = None,
    *,
    segment_size: int | None = None,
    sampling_rate: float | None = None,
    segment_seconds: float | None = None,
    channel_axis: int = 0,
) -> list[np.ndarray | SignalArray]:
    """Extract explicit half-open segments or divide into equal contiguous segments."""
    values, _, _ = _canonical(data, channel_axis)
    n_samples = values.shape[1]
    if segments is not None:
        if segment_size is not None or segment_seconds is not None:
            raise DataValidationError("segments cannot be combined with segment_size or segment_seconds")
        try:
            boundaries = [tuple(_integer(value, "segment boundary") for value in item) for item in segments]
        except TypeError as exc:
            raise DataValidationError("segments must contain (start, stop) pairs") from exc
        if not boundaries or any(len(item) != 2 for item in boundaries):
            raise DataValidationError("segments must contain non-empty (start, stop) pairs")
    else:
        if (segment_size is None) == (segment_seconds is None):
            raise DataValidationError("supply segments or exactly one of segment_size/segment_seconds")
        if segment_seconds is not None:
            signal = data if isinstance(data, SignalArray) else None
            rate = signal.sampling_rate if signal is not None else sampling_rate
            if rate is None:
                raise DataValidationError("sampling_rate is required with segment_seconds")
            seconds = _number(segment_seconds, "segment_seconds", positive=True)
            size = _integer(round(seconds * rate), "segment size in samples", 1)
        else:
            size = _integer(segment_size, "segment_size", 1)
        if size > n_samples or n_samples % size:
            raise DataValidationError("segment_size must divide the signal length exactly")
        boundaries = [(start, start + size) for start in range(0, n_samples, size)]
    previous_stop = 0
    for start, stop in boundaries:
        if start < previous_stop or stop <= start or stop > n_samples:
            raise DataValidationError("segments must be ordered, non-overlapping, and inside the signal")
        previous_stop = stop
    return [window_signal(data, start, stop, channel_axis=channel_axis) for start, stop in boundaries]


def _scipy_signal():
    try:
        from scipy import signal
    except ImportError as exc:
        raise DependencyError("SciPy is required for signal resampling, filtering, and spectral analysis") from exc
    return signal


def resample_signal(
    data: Any,
    sampling_rate: float | None = None,
    target_sampling_rate: float | None = None,
    *,
    num_samples: int | None = None,
    channel_axis: int = 0,
    method: str = "polyphase",
    window: Any = ("kaiser", 5.0),
    padtype: str = "constant",
) -> np.ndarray | SignalArray:
    """Resample along time using anti-aliased polyphase or Fourier interpolation."""
    values, original, axis = _canonical(data, channel_axis)
    signal_input = data if isinstance(data, SignalArray) else None
    if sampling_rate is None and signal_input is not None:
        sampling_rate = signal_input.sampling_rate
    if sampling_rate is None:
        raise DataValidationError("sampling_rate is required for raw arrays")
    rate = _number(sampling_rate, "sampling_rate", positive=True)
    if (target_sampling_rate is None) == (num_samples is None):
        raise DataValidationError("supply exactly one of target_sampling_rate or num_samples")
    if method not in {"polyphase", "fourier"}:
        raise DataValidationError("method must be 'polyphase' or 'fourier'")
    scipy_signal = _scipy_signal()
    try:
        if num_samples is not None:
            count = _integer(num_samples, "num_samples", 1)
            if method == "fourier":
                resampled = scipy_signal.resample(values, count, axis=-1)
            else:
                target_rate = rate * count / values.shape[1]
                ratio = Fraction(target_rate / rate).limit_denominator(10000)
                resampled = scipy_signal.resample_poly(
                    values, ratio.numerator, ratio.denominator, axis=-1, window=window, padtype=padtype
                )
                if resampled.shape[-1] != count:
                    if resampled.shape[-1] > count:
                        resampled = resampled[..., :count]
                    else:
                        resampled = scipy_signal.resample(values, count, axis=-1)
            output_rate = target_rate
        else:
            target_rate = _number(target_sampling_rate, "target_sampling_rate", positive=True)
            if method == "fourier":
                count = max(1, int(round(values.shape[1] * target_rate / rate)))
                resampled = scipy_signal.resample(values, count, axis=-1)
            else:
                ratio = Fraction(target_rate / rate).limit_denominator(10000)
                resampled = scipy_signal.resample_poly(
                    values, ratio.numerator, ratio.denominator, axis=-1, window=window, padtype=padtype
                )
            output_rate = target_rate
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"invalid resampling configuration: {exc}") from exc
    if not np.isfinite(resampled).all():
        raise DataValidationError("resampling produced non-finite values")
    updates: dict[str, Any] = {"resample": {"source_rate": rate, "target_rate": float(output_rate), "method": method}}
    if signal_input is not None:
        start = 0.0 if signal_input.timestamps is None else float(signal_input.timestamps[0])
        timestamps = start + np.arange(resampled.shape[-1], dtype=np.float64) / output_rate
        return SignalArray(
            resampled,
            sampling_rate=output_rate,
            channel_names=signal_input.channel_names,
            timestamps=timestamps,
            metadata={**signal_input.metadata, **updates},
        )
    return _restore(resampled, original, axis, metadata=updates)


def _sos_padlen(sos: np.ndarray) -> int:
    zeros = min(int(np.count_nonzero(sos[:, 2] == 0)), int(np.count_nonzero(sos[:, 5] == 0)))
    return 3 * (2 * len(sos) + 1 - zeros)


def _apply_sos(
    values: np.ndarray,
    sos: np.ndarray,
    *,
    causal: bool,
) -> np.ndarray:
    scipy_signal = _scipy_signal()
    if causal:
        filtered = scipy_signal.sosfilt(sos, values, axis=-1)
    else:
        if values.shape[-1] <= _sos_padlen(sos):
            raise DataValidationError(
                f"zero-phase filtering requires more than {_sos_padlen(sos)} samples; "
                "use causal=True or a longer signal"
            )
        filtered = scipy_signal.sosfiltfilt(sos, values, axis=-1)
    if not np.isfinite(filtered).all():
        raise DataValidationError("filtering produced non-finite values")
    return np.asarray(filtered, dtype=np.float64)


def bandpass_filter(
    data: Any,
    sampling_rate: float | None = None,
    low: float | None = None,
    high: float | None = None,
    *,
    order: int = 4,
    causal: bool = False,
    channel_axis: int = 0,
) -> np.ndarray | SignalArray:
    """Butterworth bandpass filter; zero-phase by default, causal when requested."""
    values, original, axis = _canonical(data, channel_axis)
    signal_input = data if isinstance(data, SignalArray) else None
    if sampling_rate is None and signal_input is not None:
        sampling_rate = signal_input.sampling_rate
    if sampling_rate is None:
        raise DataValidationError("sampling_rate is required for raw arrays")
    rate = _number(sampling_rate, "sampling_rate", positive=True)
    lower = _number(low, "low cutoff", positive=True)
    upper = _number(high, "high cutoff", positive=True)
    if not lower < upper < rate / 2:
        raise DataValidationError("cutoffs must satisfy 0 < low < high < sampling_rate / 2")
    degrees = _integer(order, "order", 1)
    mode = _boolean(causal, "causal")
    scipy_signal = _scipy_signal()
    try:
        sos = scipy_signal.butter(degrees, [lower, upper], btype="bandpass", fs=rate, output="sos")
    except ValueError as exc:
        raise DataValidationError(f"invalid bandpass configuration: {exc}") from exc
    filtered = _apply_sos(values, sos, causal=mode)
    return _restore(
        filtered,
        original,
        axis,
        signal=data if isinstance(data, SignalArray) else None,
        metadata={"filter": {"kind": "bandpass", "low": lower, "high": upper, "mode": "causal" if mode else "zero-phase"}},
    )


def notch_filter(
    data: Any,
    sampling_rate: float | None = None,
    frequency: float | None = None,
    *,
    quality: float = 30.0,
    causal: bool = False,
    channel_axis: int = 0,
) -> np.ndarray | SignalArray:
    """Notch a line frequency; zero-phase by default, causal when requested."""
    values, original, axis = _canonical(data, channel_axis)
    signal_input = data if isinstance(data, SignalArray) else None
    if sampling_rate is None and signal_input is not None:
        sampling_rate = signal_input.sampling_rate
    if sampling_rate is None:
        raise DataValidationError("sampling_rate is required for raw arrays")
    rate = _number(sampling_rate, "sampling_rate", positive=True)
    center = _number(frequency, "frequency", positive=True)
    q = _number(quality, "quality", positive=True)
    if center >= rate / 2:
        raise DataValidationError("notch frequency must be below sampling_rate / 2")
    mode = _boolean(causal, "causal")
    scipy_signal = _scipy_signal()
    try:
        b, a = scipy_signal.iirnotch(center, q, fs=rate)
        sos = scipy_signal.tf2sos(b, a)
    except ValueError as exc:
        raise DataValidationError(f"invalid notch configuration: {exc}") from exc
    filtered = _apply_sos(values, sos, causal=mode)
    return _restore(
        filtered,
        original,
        axis,
        signal=data if isinstance(data, SignalArray) else None,
        metadata={"filter": {"kind": "notch", "frequency": center, "quality": q, "mode": "causal" if mode else "zero-phase"}},
    )


def normalize_signal(
    data: Any,
    *,
    method: str = "zscore",
    channel_axis: int = 0,
    epsilon: float = 1e-12,
) -> np.ndarray | SignalArray:
    """Normalize each channel independently, preserving constant-channel behavior."""
    values, original, axis = _canonical(data, channel_axis)
    aliases = {"standard": "zscore", "min_max": "minmax", "robust": "robust", "l2": "l2"}
    selected = aliases.get(str(method).lower(), str(method).lower())
    eps = _number(epsilon, "epsilon", positive=True)
    if selected == "zscore":
        center = values.mean(axis=-1, keepdims=True)
        scale = values.std(axis=-1, keepdims=True)
        normalized = (values - center) / np.where(scale > eps, scale, 1.0)
    elif selected == "minmax":
        minimum = values.min(axis=-1, keepdims=True)
        maximum = values.max(axis=-1, keepdims=True)
        scale = maximum - minimum
        normalized = (values - minimum) / np.where(scale > eps, scale, 1.0)
    elif selected == "robust":
        center = np.median(values, axis=-1, keepdims=True)
        q25, q75 = np.percentile(values, [25, 75], axis=-1, keepdims=True)
        scale = q75 - q25
        normalized = (values - center) / np.where(scale > eps, scale, 1.0)
    elif selected == "l2":
        scale = np.linalg.norm(values, axis=-1, keepdims=True)
        normalized = values / np.where(scale > eps, scale, 1.0)
    else:
        raise DataValidationError("normalization method must be zscore, minmax, robust, or l2")
    return _restore(
        normalized,
        original,
        axis,
        signal=data if isinstance(data, SignalArray) else None,
        metadata={"normalization": {"method": selected}},
    )


def _baseline_indices(
    baseline: Any,
    n_samples: int,
    *,
    baseline_samples: int | None,
    baseline_duration: float | None,
    sampling_rate: float | None,
) -> np.ndarray:
    supplied = sum(value is not None for value in (baseline, baseline_samples, baseline_duration))
    if supplied != 1:
        raise DataValidationError("supply exactly one baseline specification")
    if baseline_samples is not None:
        stop = _integer(baseline_samples, "baseline_samples", 1)
        if stop > n_samples:
            raise DataValidationError("baseline_samples exceeds signal length")
        return np.arange(stop, dtype=np.int64)
    if baseline_duration is not None:
        if sampling_rate is None:
            raise DataValidationError("sampling_rate is required with baseline_duration")
        duration = _number(baseline_duration, "baseline_duration", positive=True)
        stop = _integer(round(duration * sampling_rate), "baseline duration in samples", 1)
        if stop > n_samples:
            raise DataValidationError("baseline_duration exceeds signal length")
        return np.arange(stop, dtype=np.int64)
    if isinstance(baseline, slice):
        indices = np.arange(n_samples)[baseline]
    elif isinstance(baseline, Integral) and not isinstance(baseline, (bool, np.bool_)):
        stop = _integer(baseline, "baseline", 1)
        indices = np.arange(n_samples)[:stop]
    else:
        try:
            raw = np.asarray(baseline)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("baseline must be an integer, slice, index vector, or (start, stop) pair") from exc
        if raw.ndim == 1 and raw.size == 2 and raw.dtype.kind in "iu":
            start, stop = (int(raw[0]), int(raw[1]))
            indices = np.arange(n_samples)[start:stop]
        else:
            if raw.dtype.kind == "b":
                if raw.shape != (n_samples,):
                    raise DataValidationError("boolean baseline mask must match signal length")
                indices = np.flatnonzero(raw)
            elif raw.dtype.kind in "iu":
                indices = raw.astype(np.int64)
            else:
                raise DataValidationError("baseline indices must be integers or a boolean mask")
    if indices.size == 0 or np.any(indices < 0) or np.any(indices >= n_samples):
        raise DataValidationError("baseline must select at least one valid sample")
    if len(np.unique(indices)) != len(indices):
        raise DataValidationError("baseline indices must be unique")
    return np.sort(indices)


def baseline_correct(
    data: Any,
    baseline: Any = None,
    *,
    baseline_samples: int | None = None,
    baseline_duration: float | None = None,
    sampling_rate: float | None = None,
    mode: str = "mean",
    channel_axis: int = 0,
) -> np.ndarray | SignalArray:
    """Subtract an explicitly selected baseline mean or median from every sample."""
    values, original, axis = _canonical(data, channel_axis)
    signal_input = data if isinstance(data, SignalArray) else None
    if sampling_rate is None and signal_input is not None:
        sampling_rate = signal_input.sampling_rate
    indices = _baseline_indices(
        baseline,
        values.shape[1],
        baseline_samples=baseline_samples,
        baseline_duration=baseline_duration,
        sampling_rate=sampling_rate,
    )
    if mode not in {"mean", "median"}:
        raise DataValidationError("baseline mode must be mean or median")
    statistic = values[:, indices].mean(axis=-1, keepdims=True) if mode == "mean" else np.median(values[:, indices], axis=-1, keepdims=True)
    return _restore(
        values - statistic,
        original,
        axis,
        signal=data if isinstance(data, SignalArray) else None,
        metadata={"baseline": {"mode": mode, "start": int(indices[0]), "stop": int(indices[-1]) + 1}},
    )


def _resolve_channels(
    channels: Any,
    names: Sequence[str],
    *,
    allow_slice: bool = False,
) -> list[int]:
    if allow_slice and isinstance(channels, slice):
        return list(range(len(names))[channels])
    values = [channels] if isinstance(channels, (str, bytes, Integral)) and not isinstance(channels, (bool, np.bool_)) else list(channels)
    if not values:
        raise DataValidationError("at least one channel must be selected")
    result: list[int] = []
    for value in values:
        if isinstance(value, str):
            if value not in names:
                raise DataValidationError(f"unknown channel name {value!r}")
            result.append(names.index(value))
        elif isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
            index = int(value)
            if not -len(names) <= index < len(names):
                raise DataValidationError(f"channel index {index} is out of range")
            result.append(index % len(names))
        else:
            raise DataValidationError("channels must contain integer indices or channel names")
    if len(set(result)) != len(result):
        raise DataValidationError("channel selection must not contain duplicates")
    return result


def select_channels(
    data: Any,
    channels: Any,
    *,
    channel_names: Sequence[str] | None = None,
    channel_axis: int = 0,
) -> np.ndarray | SignalArray:
    """Select channels by index, slice, or names without changing the time axis."""
    values, original, axis = _canonical(data, channel_axis)
    signal = data if isinstance(data, SignalArray) else None
    source_names = signal.channel_names if signal is not None else _names(values.shape[0], channel_names)
    indices = _resolve_channels(channels, source_names, allow_slice=True)
    selected_names = tuple(source_names[index] for index in indices)
    return _restore(
        values[indices, :],
        original,
        axis,
        signal=signal,
        channel_names=selected_names,
        metadata={"channel_selection": {"indices": tuple(indices), "names": selected_names}},
    )


def rereference(
    data: Any,
    reference: Any = "mean",
    *,
    channel_names: Sequence[str] | None = None,
    channel_axis: int = 0,
) -> np.ndarray | SignalArray:
    """Subtract a mean/median reference or selected reference channels."""
    values, original, axis = _canonical(data, channel_axis)
    signal = data if isinstance(data, SignalArray) else None
    names = signal.channel_names if signal is not None else _names(values.shape[0], channel_names)
    if isinstance(reference, str) and reference.lower() in {"mean", "average", "median"}:
        mode = reference.lower()
        ref_values = values.mean(axis=0, keepdims=True) if mode != "median" else np.median(values, axis=0, keepdims=True)
        detail: Any = mode
    else:
        indices = _resolve_channels(reference, names)
        ref_values = values[indices, :].mean(axis=0, keepdims=True)
        detail = tuple(names[index] for index in indices)
    return _restore(
        values - ref_values,
        original,
        axis,
        signal=signal,
        metadata={"rereference": {"reference": detail}},
    )


def missing_sample_report(data: Any, *, channel_axis: int = 0) -> MissingDataReport:
    """Report NaN sample counts; infinity remains a validation error."""
    values, _, _ = _canonical(data, channel_axis, allow_nan=True)
    mask = np.isnan(values)
    missing_indices = np.flatnonzero(mask.any(axis=0))
    return MissingDataReport(
        n_samples=int(values.shape[1]),
        total_missing=int(mask.sum()),
        per_channel=tuple(int(value) for value in mask.sum(axis=1)),
        missing_indices=tuple(int(value) for value in missing_indices),
        affected_channels=tuple(int(value) for value in np.flatnonzero(mask.any(axis=1))),
    )


def _check_gaps(mask: np.ndarray, max_gap: int | None) -> None:
    if max_gap is None:
        return
    limit = _integer(max_gap, "max_gap", 1)
    for channel in mask:
        padded = np.concatenate(([False], channel, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        for start, stop in zip(edges[::2], edges[1::2]):
            if int(stop - start) > limit:
                raise DataValidationError(f"missing-data gap of {int(stop - start)} samples exceeds max_gap={limit}")


def handle_missing_samples(
    data: Any,
    *,
    strategy: str = "interpolate",
    max_gap: int | None = None,
    fill_value: float = 0.0,
    channel_axis: int = 0,
    return_report: bool = False,
) -> Any:
    """Handle NaNs explicitly and optionally return a :class:`MissingDataReport`.

    Strategies are ``error``, ``interpolate``, ``drop``, ``fill``, ``forward``,
    and ``backward``. Interpolation uses nearest valid edge values outside the
    observed range. ``drop`` removes any time point missing in any channel.
    """
    values, original, axis = _canonical(data, channel_axis, allow_nan=True)
    report = missing_sample_report(data, channel_axis=channel_axis)
    selected = str(strategy).lower()
    if selected not in {"error", "interpolate", "drop", "fill", "forward", "backward"}:
        raise DataValidationError("unknown missing-sample strategy")
    want_report = _boolean(return_report, "return_report")
    if selected == "error":
        if report.total_missing:
            raise DataValidationError(f"signal contains {report.total_missing} missing samples")
        result = values.copy()
    elif selected == "drop":
        keep = ~np.isnan(values).any(axis=0)
        if not keep.any():
            raise DataValidationError("dropping missing samples would remove the entire signal")
        result = values[:, keep]
    else:
        _check_gaps(np.isnan(values), max_gap)
        result = values.copy()
        if selected == "fill":
            fill = _number(fill_value, "fill_value")
            result[np.isnan(result)] = fill
        else:
            x = np.arange(values.shape[1], dtype=np.float64)
            for channel_index, channel in enumerate(values):
                mask = np.isnan(channel)
                if not mask.any():
                    continue
                valid = ~mask
                if not valid.any():
                    raise DataValidationError(f"channel {channel_index} is entirely missing")
                if selected == "interpolate":
                    result[channel_index] = np.interp(x, x[valid], channel[valid])
                else:
                    last = float(channel[valid][0])
                    for index, value in enumerate(channel):
                        if np.isnan(value):
                            result[channel_index, index] = last
                        else:
                            last = float(value)
                    if selected == "backward":
                        following = float(channel[valid][-1])
                        for index in range(len(channel) - 1, -1, -1):
                            if np.isnan(channel[index]):
                                result[channel_index, index] = following
                            else:
                                following = float(channel[index])
    signal = data if isinstance(data, SignalArray) else None
    timestamps = None
    if signal is not None and signal.timestamps is not None:
        timestamps = signal.timestamps[~np.isnan(values).any(axis=0)] if selected == "drop" else signal.timestamps
    restored = _restore(
        result,
        original,
        axis,
        signal=signal,
        timestamps=timestamps,
        metadata={"missing_samples": {"strategy": selected, "original_missing": report.total_missing}},
    )
    return (restored, report) if want_report else restored


def align_timestamps(
    data: Any,
    timestamps: Any = None,
    *,
    target_timestamps: Any = None,
    sampling_rate: float | None = None,
    method: str = "linear",
    tolerance: float | None = None,
    fill_value: float = np.nan,
    channel_axis: int = 0,
    return_report: bool = False,
) -> Any:
    """Interpolate or nearest-neighbor align a signal to explicit target times.

    A uniform target grid is constructed when only ``sampling_rate`` is given.
    Targets farther than ``tolerance`` from a source sample are rejected. Outside
    the source range, ``fill_value`` is used; NaN is allowed for missing targets.
    """
    values, original, axis = _canonical(data, channel_axis)
    signal = data if isinstance(data, SignalArray) else None
    source = signal.timestamps if signal is not None and timestamps is None else timestamps
    source_times = _timestamps(source, values.shape[1])
    if source_times is None:
        raise DataValidationError("source timestamps are required")
    rate = signal.sampling_rate if signal is not None and sampling_rate is None else sampling_rate
    if target_timestamps is None:
        if rate is None:
            raise DataValidationError("target_timestamps or sampling_rate is required")
        rate_value = _number(rate, "sampling_rate", positive=True)
        if len(source_times) < 2:
            raise DataValidationError("at least two source timestamps are needed to build a target grid")
        count = max(1, int(round((source_times[-1] - source_times[0]) * rate_value)) + 1)
        targets = source_times[0] + np.arange(count, dtype=np.float64) / rate_value
    else:
        try:
            target_count = len(target_timestamps)
        except TypeError as exc:
            raise DataValidationError("target_timestamps must be a one-dimensional numeric vector") from exc
        targets = _timestamps(target_timestamps, target_count)
    if method not in {"linear", "nearest", "previous", "next"}:
        raise DataValidationError("alignment method must be linear, nearest, previous, or next")
    try:
        fill = float(fill_value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("fill_value must be a real number or NaN") from exc
    if np.isinf(fill):
        raise DataValidationError("fill_value must not be infinite")
    if tolerance is not None:
        limit = _number(tolerance, "tolerance", positive=True)
        nearest_distance = np.min(np.abs(targets[:, None] - source_times[None, :]), axis=1)
        if np.any(nearest_distance > limit):
            raise DataValidationError("target timestamps exceed the allowed tolerance from source samples")
    aligned = np.empty((values.shape[0], len(targets)), dtype=np.float64)
    if method == "linear":
        for channel_index, channel in enumerate(values):
            aligned[channel_index] = np.interp(targets, source_times, channel, left=fill, right=fill)
    else:
        positions = np.searchsorted(source_times, targets)
        left = np.clip(positions - 1, 0, len(source_times) - 1)
        right = np.clip(positions, 0, len(source_times) - 1)
        if method == "nearest":
            choose_right = np.abs(source_times[right] - targets) < np.abs(source_times[left] - targets)
            indices = np.where(choose_right, right, left)
        elif method == "previous":
            indices = left
        else:
            indices = right
        inside = (targets >= source_times[0]) & (targets <= source_times[-1])
        aligned[:, :] = values[:, indices]
        aligned[:, ~inside] = fill
    report = TimestampAlignmentReport(
        n_source_samples=int(len(source_times)),
        n_target_samples=int(len(targets)),
        method=method,
        source_start=float(source_times[0]),
        source_stop=float(source_times[-1]),
        target_start=float(targets[0]),
        target_stop=float(targets[-1]),
        extrapolated_samples=int(((targets < source_times[0]) | (targets > source_times[-1])).sum()),
    )
    restored = _restore(
        aligned,
        original,
        axis,
        signal=signal,
        timestamps=targets,
        metadata={"timestamp_alignment": {"method": method, "target_samples": len(targets)}},
    )
    return (restored, report) if _boolean(return_report, "return_report") else restored


def _bands(
    bands: Any,
    sampling_rate: float,
) -> dict[str, tuple[float, float]]:
    nyquist = sampling_rate / 2
    if bands is None:
        raw: list[tuple[str, Any]] = [("total", (0.0, nyquist))]
    elif isinstance(bands, Mapping):
        raw = [(str(name), value) for name, value in bands.items()]
    else:
        if isinstance(bands, (str, bytes)):
            raise DataValidationError("bands must be a mapping or sequence of (low, high) pairs")
        try:
            band_values = list(bands)
        except TypeError as exc:
            raise DataValidationError("bands must be a mapping or sequence of (low, high) pairs") from exc
        if len(band_values) == 2 and all(isinstance(value, Real) for value in band_values):
            raw = [("band_0", tuple(band_values))]
        else:
            raw = [(f"band_{index}", value) for index, value in enumerate(band_values)]
    if not raw:
        raise DataValidationError("at least one frequency band is required")
    result: dict[str, tuple[float, float]] = {}
    for name, bounds in raw:
        if not name or name in result:
            raise DataValidationError("frequency band names must be unique and non-empty")
        try:
            low, high = bounds
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"band {name!r} must be a (low, high) pair") from exc
        lower = _number(low, f"{name} low frequency", nonnegative=True)
        upper = nyquist if high is None else _number(high, f"{name} high frequency", nonnegative=True)
        if not lower < upper <= nyquist:
            raise DataValidationError(f"band {name!r} must satisfy 0 <= low < high <= sampling_rate / 2")
        result[name] = (lower, upper)
    return result


def _welch(values: np.ndarray, sampling_rate: float, *, welch_kwargs: Mapping[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    if values.shape[-1] < 2:
        raise DataValidationError("spectral analysis requires at least two samples")
    options = dict(welch_kwargs or {})
    options.setdefault("nperseg", min(256, values.shape[-1]))
    options.setdefault("noverlap", max(0, options["nperseg"] // 2))
    options.setdefault("window", "hann")
    options.setdefault("detrend", "constant")
    try:
        frequencies, psd = _scipy_signal().welch(values, fs=sampling_rate, axis=-1, **options)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"invalid Welch configuration: {exc}") from exc
    if not np.isfinite(psd).all():
        raise DataValidationError("spectral analysis produced non-finite values")
    return np.asarray(frequencies), np.asarray(psd)


def _integrate_psd(frequencies: np.ndarray, psd: np.ndarray, low: float, high: float) -> np.ndarray:
    selected = (frequencies >= low) & (frequencies <= high)
    if selected.sum() < 2:
        selected = (frequencies > low) | (frequencies < high)
    if selected.sum() < 2:
        raise DataValidationError("frequency band is too narrow for the current FFT resolution")
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        try:
            from scipy.integrate import trapezoid as integrate
        except ImportError as exc:
            raise DependencyError("SciPy is required to integrate band power") from exc
    return integrate(psd[..., selected], frequencies[selected], axis=-1)


def extract_bandpower(
    data: Any,
    sampling_rate: float | None = None,
    bands: Any = None,
    *,
    relative: bool = False,
    channel_axis: int = 0,
    welch_kwargs: Mapping[str, Any] | None = None,
) -> BandpowerResult:
    """Integrate Welch band powers and retain the PSD and channel metadata."""
    values, _, _ = _canonical(data, channel_axis)
    signal = data if isinstance(data, SignalArray) else None
    rate = signal.sampling_rate if signal is not None and sampling_rate is None else sampling_rate
    if rate is None:
        raise DataValidationError("sampling_rate is required")
    rate = _number(rate, "sampling_rate", positive=True)
    definitions = _bands(bands, rate)
    frequencies, psd = _welch(values, rate, welch_kwargs=welch_kwargs)
    total = _integrate_psd(frequencies, psd, 0.0, rate / 2)
    powers = {name: _integrate_psd(frequencies, psd, low, high) for name, (low, high) in definitions.items()}
    if _boolean(relative, "relative"):
        if np.any(total <= 0):
            raise DataValidationError("relative bandpower is undefined for zero total power")
        powers = {name: value / total for name, value in powers.items()}
    names = signal.channel_names if signal is not None else _names(values.shape[0], None)
    return BandpowerResult(
        power=powers,
        frequencies=frequencies,
        psd=psd,
        sampling_rate=rate,
        channel_names=tuple(names),
        metadata={**(signal.metadata if signal is not None else {}), "relative": bool(relative), "bands": definitions},
    )


def extract_features(
    data: Any,
    sampling_rate: float | None = None,
    *,
    bands: Any = None,
    include_time: bool = True,
    include_spectral: bool = True,
    channel_axis: int = 0,
    welch_kwargs: Mapping[str, Any] | None = None,
) -> FeatureSet:
    """Extract common time-domain and optional Welch spectral features per channel."""
    values, _, _ = _canonical(data, channel_axis)
    signal = data if isinstance(data, SignalArray) else None
    rate = signal.sampling_rate if signal is not None and sampling_rate is None else sampling_rate
    if rate is not None:
        rate = _number(rate, "sampling_rate", positive=True)
    include_time = _boolean(include_time, "include_time")
    include_spectral = _boolean(include_spectral, "include_spectral")
    if include_spectral and rate is None:
        raise DataValidationError("sampling_rate is required for spectral features")
    columns: list[np.ndarray] = []
    names: list[str] = []
    if include_time:
        centered = values - values.mean(axis=-1, keepdims=True)
        variance = values.var(axis=-1)
        try:
            from scipy import stats
        except ImportError as exc:
            raise DependencyError("SciPy is required for signal feature extraction") from exc
        skew = stats.skew(values, axis=-1, bias=True)
        kurtosis = stats.kurtosis(values, axis=-1, bias=True, fisher=True)
        time_features = {
            "mean": values.mean(axis=-1),
            "std": values.std(axis=-1),
            "min": values.min(axis=-1),
            "max": values.max(axis=-1),
            "median": np.median(values, axis=-1),
            "ptp": np.ptp(values, axis=-1),
            "rms": np.sqrt(np.mean(values**2, axis=-1)),
            "skew": np.nan_to_num(skew, nan=0.0),
            "kurtosis": np.nan_to_num(kurtosis, nan=0.0),
            "zero_crossings": np.sum(centered[:, :-1] * centered[:, 1:] < 0, axis=-1).astype(float),
            "line_length": np.sum(np.abs(np.diff(values, axis=-1)), axis=-1),
        }
        for name, feature in time_features.items():
            names.append(name)
            columns.append(np.asarray(feature, dtype=np.float64))
    if include_spectral:
        frequencies, psd = _welch(values, float(rate), welch_kwargs=welch_kwargs)
        total = _integrate_psd(frequencies, psd, 0.0, float(rate) / 2)
        denominator = np.where(total > 0, total, 1.0)
        centroid = np.sum(frequencies[None, :] * psd, axis=-1) / denominator
        dominant = frequencies[np.argmax(psd, axis=-1)]
        cumulative = np.cumsum(psd, axis=-1)
        edge_indices = np.argmax(cumulative >= 0.95 * cumulative[:, -1:], axis=-1)
        spectral = {
            "total_power": total,
            "spectral_centroid": centroid,
            "dominant_frequency": dominant,
            "spectral_edge_95": frequencies[edge_indices],
        }
        if bands is not None:
            spectral.update({f"bandpower_{name}": power for name, power in extract_bandpower(
                values, float(rate), bands, channel_axis=0, welch_kwargs=welch_kwargs
            ).power.items()})
        for name, feature in spectral.items():
            names.append(name)
            columns.append(np.asarray(feature, dtype=np.float64))
    if not columns:
        raise DataValidationError("at least one feature group must be enabled")
    matrix = np.stack(columns, axis=-1)
    if not np.isfinite(matrix).all():
        raise DataValidationError("feature extraction produced non-finite values")
    channel_names = signal.channel_names if signal is not None else _names(values.shape[0], None)
    return FeatureSet(
        values=matrix,
        feature_names=tuple(names),
        channel_names=tuple(channel_names),
        sampling_rate=rate,
        metadata={**(signal.metadata if signal is not None else {}), "feature_groups": {"time": include_time, "spectral": include_spectral}},
    )


# Descriptive aliases for callers that prefer operation-oriented names.
temporal_segmentation = segment_signal
channel_selection = select_channels
timestamp_align = align_timestamps


__all__ = [
    "BandpowerResult", "FeatureSet", "MissingDataReport", "SignalArray",
    "TimestampAlignmentReport", "WindowBatch", "align_timestamps", "bandpass_filter",
    "baseline_correct", "channel_selection", "extract_bandpower", "extract_features",
    "handle_missing_samples", "missing_sample_report", "normalize_signal", "notch_filter",
    "rereference", "resample_signal", "segment_signal", "select_channels", "sliding_windows",
    "temporal_segmentation", "timestamp_align", "window_signal",
]
