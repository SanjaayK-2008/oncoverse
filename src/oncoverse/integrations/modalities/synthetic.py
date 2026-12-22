"""Small deterministic synthetic-only fixtures for infrastructure smoke tests.

These helpers generate generic arrays, tables, images, and signals. They do not
construct or claim to contain oncology patient records.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..signals import SignalArray
from .imaging import ImageDataset
from .tabular import TabularDataset
from .timeseries import TimeSeriesDataset


def synthetic_signal(
    *,
    n_channels: int = 2,
    n_samples: int = 256,
    sampling_rate: float = 128.0,
    seed: int = 0,
    metadata: dict[str, Any] | None = None,
) -> SignalArray:
    """Generate a clearly labeled synthetic multi-channel sinusoidal signal."""
    if not isinstance(n_channels, int) or n_channels < 1 or not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError("synthetic signal dimensions must be positive and n_samples must be at least two")
    rng = np.random.default_rng(seed)
    time = np.arange(n_samples, dtype=np.float64) / sampling_rate
    values = np.stack([
        np.sin(2 * np.pi * (5.0 + 3.0 * channel) * time) + 0.1 * rng.standard_normal(n_samples)
        for channel in range(n_channels)
    ])
    return SignalArray(
        values,
        sampling_rate=sampling_rate,
        channel_names=tuple(f"synthetic_channel_{index}" for index in range(n_channels)),
        metadata={"synthetic": True, "seed": seed, **(metadata or {})},
    )


def synthetic_tabular_dataset(
    n_samples: int = 16,
    n_features: int = 3,
    *,
    seed: int = 0,
    with_targets: bool = False,
    sample_ids: Sequence[str] | None = None,
) -> TabularDataset:
    """Generate a generic synthetic numeric table, not clinical patient data."""
    if n_samples < 1 or n_features < 1:
        raise ValueError("synthetic table dimensions must be positive")
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.standard_normal((n_samples, n_features)),
        columns=[f"synthetic_feature_{index}" for index in range(n_features)],
    )
    frame.attrs["synthetic"] = True
    targets = None if not with_targets else rng.integers(0, 2, size=n_samples)
    return TabularDataset(
        frame,
        targets,
        sample_ids=sample_ids,
        attrs={"synthetic": True, "seed": seed},
    )


def synthetic_image_dataset(
    n_samples: int = 4,
    *,
    height: int = 16,
    width: int = 16,
    channels: int = 3,
    seed: int = 0,
    sample_ids: Sequence[str] | None = None,
) -> ImageDataset:
    """Generate generic synthetic image arrays with no medical interpretation."""
    if n_samples < 1 or height < 1 or width < 1 or channels not in (1, 3, 4):
        raise ValueError("invalid synthetic image dimensions")
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(n_samples, height, width, channels), dtype=np.uint8)
    return ImageDataset(
        images,
        sample_ids=sample_ids,
        attrs={"synthetic": True, "seed": seed},
    )


def synthetic_time_series_dataset(
    n_samples: int = 4,
    *,
    n_channels: int = 2,
    n_timepoints: int = 128,
    sampling_rate: float = 128.0,
    seed: int = 0,
    sample_ids: Sequence[str] | None = None,
) -> TimeSeriesDataset:
    """Generate a labeled synthetic time-series collection for smoke tests."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(seed)
    time = np.arange(n_timepoints, dtype=np.float64) / sampling_rate
    values = np.stack([
        np.stack([
            np.sin(2 * np.pi * (4.0 + sample_index + channel) * time) + 0.05 * rng.standard_normal(n_timepoints)
            for channel in range(n_channels)
        ])
        for sample_index in range(n_samples)
    ])
    return TimeSeriesDataset(
        values,
        sampling_rate=sampling_rate,
        channel_names=tuple(f"synthetic_channel_{index}" for index in range(n_channels)),
        sample_ids=sample_ids,
        attrs={"synthetic": True, "seed": seed},
    )


__all__ = [
    "synthetic_image_dataset", "synthetic_signal", "synthetic_tabular_dataset",
    "synthetic_time_series_dataset",
]
