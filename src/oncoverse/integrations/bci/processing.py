"""Configurable, reusable EEG preprocessing and window/feature preparation.

All filtering, resampling, normalization, windowing, and feature mathematics is
delegated to :mod:`oncoverse.integrations.signals`. Device adapters remain raw.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from numbers import Real
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..signals import (
    BandpowerResult,
    FeatureSet,
    SignalArray,
    WindowBatch,
    bandpass_filter,
    baseline_correct,
    extract_bandpower,
    extract_features,
    notch_filter,
    normalize_signal,
    rereference,
    resample_signal,
    select_channels,
    sliding_windows,
)
from .base import StreamChunk


DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

PRESET_BANDS = DEFAULT_BANDS


def _pair(value: Any, name: str) -> tuple[float, float]:
    try:
        low, high = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a (low, high) pair") from exc
    if not isinstance(low, Real) or not isinstance(high, Real) or not math.isfinite(low) or not math.isfinite(high):
        raise ValueError(f"{name} values must be finite numbers")
    if low <= 0 or high <= low:
        raise ValueError(f"{name} must satisfy 0 < low < high")
    return float(low), float(high)


@dataclass(frozen=True)
class ProcessingConfig:
    """Declarative processing policy; no policy is applied inside adapters."""

    band: str | None = None
    bandpass: tuple[float, float] | None = None
    notch: float | Sequence[float] | None = None
    target_sampling_rate: float | None = None
    channel_names: tuple[str, ...] | None = None
    rereference: str | Sequence[str] | bool | None = None
    baseline: bool | float | Sequence[int] = True
    baseline_duration: float = 0.1
    baseline_mode: str = "mean"
    normalize: str | None = "zscore"
    normalization_method: str | None = None
    window_seconds: float | None = 1.0
    stride_seconds: float | None = 0.5
    filter_order: int = 4
    causal: bool = False
    resample_method: str = "polyphase"
    extract_features: bool = True
    include_bandpower: bool = True
    include_time_features: bool = True
    include_spectral_features: bool = True
    feature_bands: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_BANDS))
    artifact_threshold: float | None = None
    artifact_z_threshold: float | None = 6.0
    reject_artifacts: bool = False

    def __post_init__(self) -> None:
        if self.band is not None:
            if not isinstance(self.band, str) or self.band.lower() not in DEFAULT_BANDS:
                raise ValueError(f"unknown EEG band; choose from {list(DEFAULT_BANDS)}")
            object.__setattr__(self, "band", self.band.lower())
        if self.bandpass is not None:
            object.__setattr__(self, "bandpass", _pair(self.bandpass, "bandpass"))
        if self.target_sampling_rate is not None and (
            not isinstance(self.target_sampling_rate, Real)
            or not math.isfinite(self.target_sampling_rate)
            or self.target_sampling_rate <= 0
        ):
            raise ValueError("target_sampling_rate must be positive and finite")
        if self.channel_names is not None:
            object.__setattr__(self, "channel_names", tuple(self.channel_names))
        if self.notch is not None:
            values = (self.notch,) if isinstance(self.notch, Real) else tuple(self.notch)
            if any(not isinstance(value, Real) or not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError("notch frequencies must be positive and finite")
            object.__setattr__(self, "notch", tuple(float(value) for value in values))
        if not isinstance(self.baseline, (bool, Real, tuple, list)):
            raise ValueError("baseline must be boolean, duration, or (start, stop) sample indices")
        if not isinstance(self.baseline_duration, Real) or not math.isfinite(self.baseline_duration) or self.baseline_duration <= 0:
            raise ValueError("baseline_duration must be positive and finite")
        if self.baseline_mode not in {"mean", "median"}:
            raise ValueError("baseline_mode must be 'mean' or 'median'")
        method = self.normalization_method or self.normalize
        if method is not None and method not in {"zscore", "minmax", "robust", "l2"}:
            raise ValueError("normalize must be zscore, minmax, robust, l2, or None")
        object.__setattr__(self, "normalize", method)
        for name in ("window_seconds", "stride_seconds"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, Real) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite or None")
        if isinstance(self.filter_order, bool) or not isinstance(self.filter_order, int) or self.filter_order < 1:
            raise ValueError("filter_order must be a positive integer")
        if not isinstance(self.causal, bool):
            raise TypeError("causal must be boolean")
        if self.resample_method not in {"polyphase", "fourier"}:
            raise ValueError("resample_method must be 'polyphase' or 'fourier'")
        for name in ("extract_features", "include_bandpower", "include_time_features", "include_spectral_features", "reject_artifacts"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        bands = {str(name): _pair(bounds, f"feature band {name}") for name, bounds in self.feature_bands.items()}
        object.__setattr__(self, "feature_bands", bands)
        for name in ("artifact_threshold", "artifact_z_threshold"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, Real) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite or None")


@dataclass(frozen=True)
class ArtifactReport:
    global_artifact: bool
    per_channel: np.ndarray
    max_absolute: np.ndarray
    robust_z: np.ndarray

    @property
    def channel_names_affected(self) -> tuple[int, ...]:
        return tuple(int(index) for index in np.flatnonzero(self.per_channel))


def inspect_artifacts(
    samples: np.ndarray,
    *,
    threshold: float | None = None,
    z_threshold: float | None = 6.0,
) -> ArtifactReport:
    """Inspect amplitude/transients without modifying or rejecting data."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("samples must have non-empty shape (samples, channels)")
    if not np.isfinite(values).all():
        raise ValueError("artifact inspection requires finite samples")
    maximum = np.max(np.abs(values), axis=0)
    center = np.median(values, axis=0)
    mad = np.median(np.abs(values - center), axis=0)
    scale = 1.4826 * mad
    safe_scale = np.where(scale > 1e-12, scale, np.std(values, axis=0))
    safe_scale = np.where(safe_scale > 1e-12, safe_scale, 1.0)
    robust_z = np.max(np.abs(values - center) / safe_scale, axis=0)
    affected = np.zeros(values.shape[1], dtype=bool)
    if threshold is not None:
        affected |= maximum > threshold
    if z_threshold is not None:
        affected |= robust_z > z_threshold
    return ArtifactReport(bool(np.any(affected)), affected, maximum, robust_z)


@dataclass(frozen=True)
class ProcessedSignal:
    signal: SignalArray
    features: FeatureSet | None = None
    bandpower: BandpowerResult | None = None
    artifacts: ArtifactReport | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def samples(self) -> np.ndarray:
        return self.signal.values.T

    @property
    def timestamps(self) -> np.ndarray:
        return self.signal.time


@dataclass(frozen=True)
class WindowedData:
    """Windows in shared channel-first layout ``(windows, channels, samples)``."""
    windows: np.ndarray
    starts: np.ndarray
    stops: np.ndarray
    timestamps: np.ndarray
    sampling_rate: float
    channel_names: tuple[str, ...]
    features: np.ndarray | None = None
    feature_names: tuple[str, ...] = ()
    artifacts: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.windows)

    @property
    def model_inputs(self) -> np.ndarray:
        if self.features is not None:
            return self.features
        return self.windows.reshape(len(self.windows), -1)


class SignalProcessor:
    """Apply an explicit processing policy using shared stateless signal APIs."""

    def __init__(self, config: ProcessingConfig | str | Mapping[str, Any] | None = None, **overrides: Any) -> None:
        if isinstance(config, str):
            config = processing_preset(config, **overrides)
            overrides = {}
        elif config is None:
            config = ProcessingConfig(**overrides)
            overrides = {}
        elif isinstance(config, Mapping):
            config = ProcessingConfig(**{**dict(config), **overrides})
            overrides = {}
        elif isinstance(config, ProcessingConfig):
            if overrides:
                values = config.__dict__.copy()
                values.update(overrides)
                config = ProcessingConfig(**values)
        else:
            raise TypeError("config must be ProcessingConfig, preset name, mapping, or None")
        self.config = config

    @staticmethod
    def _as_signal(
        data: StreamChunk | SignalArray | np.ndarray,
        sampling_rate: float | None,
        timestamps: np.ndarray | None,
        channel_names: Sequence[str] | None,
    ) -> SignalArray:
        if isinstance(data, StreamChunk):
            rate, names, times = data.sampling_rate, data.channel_names, data.timestamps
            values = data.samples
        elif isinstance(data, SignalArray):
            return data
        else:
            values = np.asarray(data)
            rate, names, times = sampling_rate, channel_names, timestamps
            if values.ndim == 1:
                values = values[:, None]
            if values.ndim != 2:
                raise ValueError("samples must have shape (samples, channels)")
        if rate is None:
            raise ValueError("sampling_rate is required")
        if names is None:
            names = tuple(f"channel_{index}" for index in range(values.shape[1]))
        if times is None:
            times = np.arange(values.shape[0], dtype=np.float64) / float(rate)
        else:
            times = np.asarray(times, dtype=np.float64)
            if len(times) != values.shape[0]:
                raise ValueError("timestamps must align with samples")
            if np.any(np.diff(times) <= 0):
                start = float(times[0]) if len(times) else 0.0
                times = start + np.arange(values.shape[0], dtype=np.float64) / float(rate)
        return SignalArray(np.asarray(values).T, float(rate), tuple(names), times)

    def process(
        self,
        data: StreamChunk | SignalArray | np.ndarray,
        *,
        sampling_rate: float | None = None,
        timestamps: np.ndarray | None = None,
        channel_names: Sequence[str] | None = None,
    ) -> ProcessedSignal:
        config = self.config
        signal = self._as_signal(data, sampling_rate, timestamps, channel_names)
        source_sampling_rate = signal.sampling_rate
        raw = signal.values.T
        artifacts = inspect_artifacts(
            raw,
            threshold=config.artifact_threshold,
            z_threshold=config.artifact_z_threshold,
        )
        if config.channel_names is not None:
            signal = select_channels(signal, config.channel_names)
            artifacts = inspect_artifacts(
                signal.values.T,
                threshold=config.artifact_threshold,
                z_threshold=config.artifact_z_threshold,
            )
        if config.rereference is not None and config.rereference is not False:
            reference = "mean" if config.rereference is True else config.rereference
            signal = rereference(signal, reference)
        if config.baseline is not False and config.baseline is not None:
            if isinstance(config.baseline, (tuple, list)):
                signal = baseline_correct(signal, tuple(config.baseline), mode=config.baseline_mode)
            else:
                duration = float(config.baseline) if config.baseline is not True else config.baseline_duration
                count = max(1, min(signal.n_samples, round(duration * signal.sampling_rate)))
                signal = baseline_correct(signal, baseline_samples=count, mode=config.baseline_mode)
        if config.notch is not None:
            for frequency in config.notch:  # type: ignore[union-attr]
                signal = notch_filter(
                    signal, signal.sampling_rate, frequency,
                    quality=30.0, causal=config.causal,
                )
        if config.bandpass is not None:
            low, high = config.bandpass
            target = config.target_sampling_rate or signal.sampling_rate
            if high >= min(signal.sampling_rate, target) / 2:
                raise ValueError(
                    f"bandpass high cutoff {high} must be below Nyquist for source/target rate {min(signal.sampling_rate, target) / 2}"
                )
            signal = bandpass_filter(
                signal, signal.sampling_rate, low, high,
                order=config.filter_order, causal=config.causal,
            )
        if config.target_sampling_rate is not None and not math.isclose(
            signal.sampling_rate, config.target_sampling_rate, rel_tol=1e-12,
        ):
            signal = resample_signal(
                signal, signal.sampling_rate, config.target_sampling_rate,
                method=config.resample_method,
            )
        if config.normalize is not None:
            signal = normalize_signal(signal, method=config.normalize)
        features = None
        if config.extract_features:
            features = extract_features(
                signal,
                include_time=config.include_time_features,
                include_spectral=config.include_spectral_features,
                bands=config.feature_bands if config.include_bandpower else None,
            )
        bandpower = None
        if config.include_bandpower:
            bandpower = extract_bandpower(signal, bands=config.feature_bands)
        return ProcessedSignal(
            signal=signal,
            features=features,
            bandpower=bandpower,
            artifacts=artifacts,
            metadata={
                "preset": config.band,
                "source_sampling_rate": source_sampling_rate,
                "output_sampling_rate": signal.sampling_rate,
                "channels": list(signal.channel_names),
                "global_artifact": artifacts.global_artifact,
            },
        )

    def windows(
        self,
        data: StreamChunk | SignalArray | np.ndarray,
        *,
        sampling_rate: float | None = None,
        timestamps: np.ndarray | None = None,
        channel_names: Sequence[str] | None = None,
    ) -> WindowedData:
        config = self.config
        processed = self.process(
            data, sampling_rate=sampling_rate, timestamps=timestamps, channel_names=channel_names,
        )
        signal = processed.signal
        if config.window_seconds is None:
            size = signal.n_samples
            step = size if config.stride_seconds is None else max(1, round(config.stride_seconds * signal.sampling_rate))
            size_seconds = None
            step_seconds = None
        else:
            size_seconds = config.window_seconds
            step_seconds = config.stride_seconds
            size = step = None
        if size is not None:
            if size > signal.n_samples:
                raise ValueError("window size exceeds processed signal length")
            batch = sliding_windows(signal, window_size=size, stride=step)
        else:
            batch = sliding_windows(
                signal, window_seconds=size_seconds, stride_seconds=step_seconds,
            )
        if not isinstance(batch, WindowBatch):
            raise TypeError("shared signal API did not return WindowBatch")
        window_times = signal.time[batch.stops - 1]
        artifact_mask = None
        feature_values = None
        feature_names: tuple[str, ...] = ()
        if config.extract_features:
            per_window = []
            for window in batch.windows:
                feature_set = extract_features(
                    SignalArray(window, signal.sampling_rate, signal.channel_names),
                    include_time=config.include_time_features,
                    include_spectral=config.include_spectral_features,
                    bands=config.feature_bands if config.include_bandpower else None,
                )
                per_window.append(feature_set.values.reshape(-1))
            feature_values = np.stack(per_window, axis=0)
            feature_names = tuple(
                f"{channel}:{name}"
                for channel in signal.channel_names
                for name in feature_set.feature_names
            )
        if config.artifact_threshold is not None or config.artifact_z_threshold is not None:
            artifact_mask = np.asarray([
                inspect_artifacts(
                    window.T,
                    threshold=config.artifact_threshold,
                    z_threshold=config.artifact_z_threshold,
                ).global_artifact
                for window in batch.windows
            ], dtype=bool)
        keep = np.ones(len(batch), dtype=bool)
        if config.reject_artifacts and artifact_mask is not None:
            keep = ~artifact_mask
        metadata = {
            **dict(processed.metadata),
            **dict(batch.metadata),
            "n_windows_total": len(batch),
            "n_windows_retained": int(keep.sum()),
        }
        return WindowedData(
            windows=np.asarray(batch.windows)[keep],
            starts=batch.starts[keep],
            stops=batch.stops[keep],
            timestamps=np.asarray(window_times)[keep],
            sampling_rate=signal.sampling_rate,
            channel_names=tuple(signal.channel_names),
            features=None if feature_values is None else feature_values[keep],
            feature_names=feature_names,
            artifacts=None if artifact_mask is None else artifact_mask[keep],
            metadata=metadata,
        )

    prepare = windows


def processing_preset(name: str, *, sampling_rate: float | None = None, **overrides: Any) -> ProcessingConfig:
    """Create a delta/theta/alpha/beta/gamma processing policy."""
    if not isinstance(name, str) or name.lower() not in DEFAULT_BANDS:
        raise ValueError(f"unknown EEG preset {name!r}; choose from {list(DEFAULT_BANDS)}")
    band = name.lower()
    bounds = DEFAULT_BANDS[band]
    values: dict[str, Any] = {
        "band": band,
        "bandpass": bounds,
        "feature_bands": {band: bounds},
        "window_seconds": 1.0,
        "stride_seconds": 0.5,
    }
    if sampling_rate is not None:
        if not isinstance(sampling_rate, Real) or not math.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive and finite")
        if bounds[1] >= sampling_rate / 2:
            raise ValueError(f"{band} preset high cutoff must be below Nyquist ({sampling_rate / 2})")
        values["target_sampling_rate"] = float(sampling_rate)
    values.update(overrides)
    return ProcessingConfig(**values)


def list_presets() -> tuple[str, ...]:
    return tuple(DEFAULT_BANDS)


def process_signal(
    data: StreamChunk | SignalArray | np.ndarray,
    *,
    preset: str | None = None,
    config: ProcessingConfig | None = None,
    **kwargs: Any,
) -> ProcessedSignal:
    processor = SignalProcessor(config or (processing_preset(preset) if preset else None))
    return processor.process(data, **kwargs)


EEGPreprocessor = SignalProcessor
BCIProcessor = SignalProcessor
get_preset = processing_preset
get_processing_preset = processing_preset
EEG_PRESETS = DEFAULT_BANDS


__all__ = [
    "ArtifactReport", "BCIProcessor", "DEFAULT_BANDS", "EEG_PRESETS", "EEGPreprocessor", "PRESET_BANDS",
    "ProcessedSignal", "ProcessingConfig", "SignalProcessor", "WindowedData",
    "get_preset", "get_processing_preset", "inspect_artifacts", "list_presets",
    "process_signal", "processing_preset",
]
