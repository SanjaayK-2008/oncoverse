"""Image modality utilities that reuse OncoVerse loading and preprocessing.

No geometric or intensity augmentation is applied automatically. Resizing,
normalization, tensor conversion, and caller-supplied transforms are opt-in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
from itertools import product
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...core.exceptions import DataValidationError, DependencyError
from ..imaging import load_image, preprocess_image
from ..lazy import OptionalDependencyError
from .base import ModalityDataset


def _is_path(value: Any) -> bool:
    return isinstance(value, (str, Path))


def _is_pillow(value: Any) -> bool:
    return type(value).__module__.startswith("PIL.")


def _prepare_image_backend(backend: str) -> None:
    # The existing lazy loader returns the top-level PIL package; importing the
    # Image submodule makes Pillow's public Image attribute available to it.
    if str(backend).lower() in {"pillow", "torchvision"}:
        try:
            importlib.import_module("PIL.Image")
        except ImportError as exc:
            raise DependencyError("Pillow is required for image loading and preprocessing") from exc


def _preprocess(*args: Any, **kwargs: Any) -> Any:
    _prepare_image_backend(str(kwargs.get("backend", "pillow")))
    return preprocess_image(*args, **kwargs)


def _load(source: Any, *, backend: str = "pillow", color: str = "rgb") -> Any:
    try:
        if _is_path(source):
            _prepare_image_backend(backend)
            return load_image(source, backend=backend, color=color)
        if _is_pillow(source):
            return source.copy()
        if hasattr(source, "detach") and hasattr(source, "cpu"):
            return source.detach().cpu().numpy().copy()
        return np.array(source, copy=True)
    except OptionalDependencyError as exc:
        raise DependencyError(str(exc)) from exc
    except (TypeError, ValueError, FileNotFoundError) as exc:
        raise DataValidationError(f"could not load image: {exc}") from exc


def _numeric(image: Any) -> np.ndarray:
    if _is_pillow(image):
        values = np.asarray(image)
    elif hasattr(image, "detach") and hasattr(image, "cpu"):
        values = image.detach().cpu().numpy()
        if values.ndim == 3 and values.shape[0] in (1, 3, 4):
            values = np.moveaxis(values, 0, -1)
    else:
        try:
            values = np.asarray(image)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("image must be a regular numeric array") from exc
    if values.ndim not in (2, 3) or values.size == 0:
        raise DataValidationError("image must be a non-empty 2D or 3D array")
    if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise DataValidationError("image must contain finite real numeric values")
    return np.array(values, copy=True)


@dataclass(frozen=True)
class ImageInfo:
    shape: tuple[int, ...]
    spatial_shape: tuple[int, ...]
    channels: int | None
    ndim: int
    dtype: str
    mode: str | None
    minimum: float
    maximum: float
    layout: str

    @property
    def is_volume(self) -> bool:
        return len(self.spatial_shape) == 3


def inspect_image(image: Any, *, backend: str = "pillow", color: str = "rgb") -> ImageInfo:
    """Inspect dimensions, channel layout, dtype, and finite intensity range."""
    loaded = _load(image, backend=backend, color=color)
    values = _numeric(loaded)
    channel_last = values.ndim == 3 and values.shape[-1] in (1, 3, 4)
    layout = "HW" if values.ndim == 2 else "HWC" if channel_last else "HWD"
    spatial = tuple(values.shape) if values.ndim == 2 else tuple(values.shape[:-1]) if channel_last else tuple(values.shape)
    channels = None if values.ndim == 2 or not channel_last else int(values.shape[-1])
    return ImageInfo(
        shape=tuple(values.shape),
        spatial_shape=spatial,
        channels=channels,
        ndim=int(values.ndim),
        dtype=str(values.dtype),
        mode=getattr(loaded, "mode", None),
        minimum=float(values.min()),
        maximum=float(values.max()),
        layout=layout,
    )


def _pair(value: Any, name: str) -> tuple[int, int]:
    if isinstance(value, (str, bytes)):
        raise DataValidationError(f"{name} must be (width, height)")
    try:
        width, height = value
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must be (width, height)") from exc
    result = []
    for item in (width, height):
        if not isinstance(item, Integral) or isinstance(item, (bool, np.bool_)) or item < 1:
            raise DataValidationError(f"{name} values must be positive integers")
        result.append(int(item))
    return result[0], result[1]


def resize_image(
    image: Any,
    size: Sequence[int],
    *,
    interpolation: str = "bilinear",
    backend: str = "pillow",
    color: str = "rgb",
    return_tensor: bool = False,
) -> Any:
    """Resize through the existing validated ``preprocess_image`` implementation."""
    width, height = _pair(size, "size")
    try:
        return _preprocess(
            image,
            size=(width, height),
            backend=backend,
            normalize=False,
            color=color,
            return_tensor=return_tensor,
            interpolation=interpolation,
        )
    except OptionalDependencyError as exc:
        raise DependencyError(str(exc)) from exc
    except (TypeError, ValueError, FileNotFoundError) as exc:
        raise DataValidationError(f"image resize failed: {exc}") from exc


def _channel_stats(values: np.ndarray, mean: Any, std: Any) -> tuple[np.ndarray, np.ndarray]:
    channels = 1 if values.ndim == 2 else values.shape[-1]

    def vector(value: Any, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.ndim == 0:
            array = np.repeat(array, channels)
        if array.shape != (channels,) or not np.isfinite(array).all():
            raise DataValidationError(f"{name} must contain one finite value per channel")
        return array

    center = vector(mean, "mean") if mean is not None else None
    scale = vector(std, "std") if std is not None else None
    if (center is None) != (scale is None):
        raise DataValidationError("mean and std must be supplied together")
    if scale is not None and np.any(scale <= 0):
        raise DataValidationError("std values must be positive")
    return center, scale


def _tensor_or_array(values: np.ndarray, return_tensor: bool) -> Any:
    if not return_tensor:
        return np.array(values, copy=True)
    try:
        import torch
    except ImportError as exc:
        raise DependencyError("PyTorch is required for tensor image output") from exc
    if values.ndim == 2:
        values = values[None, :, :]
    else:
        values = np.moveaxis(values, -1, 0)
    return torch.as_tensor(values, dtype=torch.float32)


def normalize_image(
    image: Any,
    *,
    method: str = "zscore",
    mean: Any = None,
    std: Any = None,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    return_tensor: bool = False,
) -> Any:
    """Apply an explicitly requested intensity normalization.

    ``scale`` delegates to ``preprocess_image(normalize=True)``. Other methods
    operate on finite NumPy intensities without clipping or resizing. Statistics
    are per channel unless explicit ``mean`` and ``std`` are supplied.
    """
    values = _numeric(image)
    selected = str(method).lower()
    if selected == "scale":
        height, width = values.shape[:2]
        color = "gray" if values.ndim == 2 else "rgba" if values.shape[-1] == 4 else "rgb"
        try:
            return _preprocess(
                values,
                size=(width, height),
                normalize=True,
                color=color,
                return_tensor=return_tensor,
                interpolation="nearest",
            )
        except OptionalDependencyError as exc:
            raise DependencyError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"image scaling failed: {exc}") from exc
    channel_values = values[None, ...] if values.ndim == 2 else values
    center, scale = _channel_stats(values, mean, std)
    if selected == "zscore":
        if center is None:
            center = channel_values.mean(axis=(0, 1), keepdims=True)
        if scale is None:
            scale = channel_values.std(axis=(0, 1), keepdims=True)
        normalized = (channel_values - center.reshape(1, 1, -1)) / np.where(scale.reshape(1, 1, -1) > 0, scale.reshape(1, 1, -1), 1.0)
    elif selected == "minmax":
        if center is not None or scale is not None:
            raise DataValidationError("explicit mean/std are only supported for zscore")
        minimum = channel_values.min(axis=(0, 1), keepdims=True)
        maximum = channel_values.max(axis=(0, 1), keepdims=True)
        span = maximum - minimum
        normalized = (channel_values - minimum) / np.where(span > 0, span, 1.0)
    elif selected == "percentile":
        if center is not None or scale is not None:
            raise DataValidationError("explicit mean/std are only supported for zscore")
        lower = float(lower_percentile)
        upper = float(upper_percentile)
        if not np.isfinite(lower) or not np.isfinite(upper) or not 0 <= lower < upper <= 100:
            raise DataValidationError("percentiles must satisfy 0 <= lower_percentile < upper_percentile <= 100")
        low_values = np.percentile(channel_values, lower, axis=(0, 1), keepdims=True)
        high_values = np.percentile(channel_values, upper, axis=(0, 1), keepdims=True)
        span = high_values - low_values
        normalized = np.clip((channel_values - low_values) / np.where(span > 0, span, 1.0), 0.0, 1.0)
    else:
        raise DataValidationError("image normalization method must be scale, zscore, minmax, or percentile")
    if values.ndim == 2:
        normalized = normalized[0]
    if not np.isfinite(normalized).all():
        raise DataValidationError("image normalization produced non-finite values")
    return _tensor_or_array(np.asarray(normalized, dtype=np.float64), return_tensor)


def augment_image(image: Any, transform: Any) -> Any:
    """Apply a caller-owned augmentation/transform; no default augmentation exists."""
    if not callable(transform):
        raise DataValidationError("image augmentation transform must be callable")
    try:
        result = transform(_load(image))
    except OptionalDependencyError as exc:
        raise DependencyError(str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"image transform failed: {exc}") from exc
    _numeric(result)
    return result


@dataclass(frozen=True)
class PatchBatch:
    patches: np.ndarray
    coordinates: tuple[tuple[int, ...], ...]
    source_shape: tuple[int, ...]
    patch_size: tuple[int, ...]
    stride: tuple[int, ...]
    metadata: Mapping[str, Any]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        values = np.asarray(self.patches, dtype=dtype)
        return values.copy() if copy else values

    def __len__(self) -> int:
        return len(self.coordinates)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.patches[index]


def extract_patches(
    image: Any,
    patch_size: Sequence[int] | int,
    *,
    stride: Sequence[int] | int | None = None,
    channels_last: bool | None = None,
    return_metadata: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> np.ndarray | PatchBatch:
    """Extract exhaustive 2D/3D patches with optional spatial coordinates."""
    values = _numeric(image)
    if not isinstance(channels_last, (bool, np.bool_, type(None))):
        raise DataValidationError("channels_last must be boolean or None")
    if channels_last is None:
        channels_last = values.ndim == 3 and values.shape[-1] in (1, 3, 4)
    spatial_ndim = values.ndim - 1 if channels_last else values.ndim
    if spatial_ndim not in (2, 3):
        raise DataValidationError("patch extraction requires 2D or 3D spatial data")

    def sizes(value: Any, name: str) -> tuple[int, ...]:
        raw = (value,) * spatial_ndim if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) else tuple(value)
        if len(raw) != spatial_ndim or any(not isinstance(item, Integral) or isinstance(item, (bool, np.bool_)) or item < 1 for item in raw):
            raise DataValidationError(f"{name} must contain one positive integer per spatial dimension")
        return tuple(int(item) for item in raw)

    patch = sizes(patch_size, "patch_size")
    step = patch if stride is None else sizes(stride, "stride")
    spatial_shape = tuple(values.shape[:spatial_ndim])
    if any(size > extent for size, extent in zip(patch, spatial_shape)):
        raise DataValidationError("patch_size exceeds an image spatial dimension")
    starts = [range(0, extent - size + 1, increment) for extent, size, increment in zip(spatial_shape, patch, step)]
    coordinates = tuple(product(*starts))
    patches = []
    for coordinate in coordinates:
        selection = tuple(slice(start, start + size) for start, size in zip(coordinate, patch))
        if channels_last:
            selection = (*selection, slice(None))
        patches.append(values[selection])
    result = np.stack(patches, axis=0)
    if return_metadata:
        return PatchBatch(
            patches=result,
            coordinates=coordinates,
            source_shape=tuple(values.shape),
            patch_size=patch,
            stride=step,
            metadata=dict(metadata or {}),
        )
    return result


class ImageDataset(ModalityDataset):
    """Lazy image dataset preserving paths/arrays/Pillow images and row metadata."""

    modality = "image"

    def __init__(
        self,
        data: Any,
        targets: Any = None,
        *,
        size: Sequence[int] | None = None,
        backend: str = "pillow",
        color: str = "rgb",
        preprocess: bool = False,
        normalize: bool = False,
        mean: Any = None,
        std: Any = None,
        interpolation: str = "bilinear",
        return_tensor: bool = False,
        transform: Any = None,
        return_metadata: bool = False,
        metadata: Any = None,
        sample_ids: Any = None,
        subject_ids: Any = None,
        session_ids: Any = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        if _is_path(data) or _is_pillow(data) or hasattr(data, "detach"):
            sources = [data]
        elif isinstance(data, np.ndarray) and data.ndim in (2, 3):
            sources = [data]
        elif isinstance(data, np.ndarray) and data.ndim == 4:
            sources = [data[index] for index in range(data.shape[0])]
        elif isinstance(data, (str, bytes)):
            raise DataValidationError("image data must be a local path, image, or collection of images")
        else:
            try:
                sources = list(data)
            except TypeError as exc:
                raise DataValidationError("image data must be a local path, image, or collection of images") from exc
        if not sources:
            raise DataValidationError("image dataset must contain at least one image")
        if not isinstance(preprocess, (bool, np.bool_)) or not isinstance(return_tensor, (bool, np.bool_)):
            raise DataValidationError("preprocess and return_tensor must be boolean")
        if not isinstance(normalize, (bool, np.bool_)):
            raise DataValidationError("normalize must be boolean")
        if not isinstance(return_metadata, (bool, np.bool_)):
            raise DataValidationError("return_metadata must be boolean")
        if transform is not None and not callable(transform):
            raise DataValidationError("transform must be callable or None")
        if preprocess and size is None:
            raise DataValidationError("size is required when preprocess=True; automatic resizing is disabled")
        if mean is not None and std is None or std is not None and mean is None:
            raise DataValidationError("mean and std must be supplied together")
        self.sources = list(sources)
        self.targets = None if targets is None else np.asarray(targets)
        if self.targets is not None and self.targets.ndim not in (1, 2):
            raise DataValidationError("image targets must be one- or two-dimensional")
        if self.targets is not None and len(self.targets) != len(self.sources):
            raise DataValidationError("image targets must align with image samples")
        if self.targets is not None:
            if self.targets.dtype.kind in "fc" and not np.isfinite(self.targets).all():
                raise DataValidationError("image targets must not contain missing or infinite numeric values")
            if self.targets.dtype.kind == "O" and any(bool(pd.isna(value)) for value in self.targets.flat):
                raise DataValidationError("image targets must not contain missing values")
        self.size = None if size is None else _pair(size, "size")
        self.backend = str(backend)
        self.color = str(color)
        self.preprocess = bool(preprocess)
        self.normalize = bool(normalize)
        self.mean = mean
        self.std = std
        self.interpolation = str(interpolation)
        self.return_tensor = bool(return_tensor)
        self.transform = transform
        self.return_metadata = bool(return_metadata)
        super().__init__(
            self.sources,
            metadata=metadata,
            sample_ids=sample_ids,
            subject_ids=subject_ids,
            session_ids=session_ids,
            attrs=attrs,
        )

    def inspect(self, index: int) -> ImageInfo:
        return inspect_image(self.sources[index], backend=self.backend, color=self.color)

    def inspect_all(self) -> list[ImageInfo]:
        return [self.inspect(index) for index in range(len(self))]

    def _item(self, index: int) -> Any:
        image = _load(self.sources[index], backend=self.backend, color=self.color)
        if self.transform is not None:
            image = augment_image(image, self.transform)
        if self.preprocess:
            try:
                value = _preprocess(
                    image,
                    size=self.size,
                    backend=self.backend,
                    normalize=self.normalize,
                    color=self.color,
                    return_tensor=self.return_tensor,
                    interpolation=self.interpolation,
                    mean=self.mean,
                    std=self.std,
                )
            except OptionalDependencyError as exc:
                raise DependencyError(str(exc)) from exc
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"image preprocessing failed: {exc}") from exc
            _numeric(value)
        elif self.return_tensor:
            value = _tensor_or_array(_numeric(image), True)
        else:
            value = image.copy() if _is_pillow(image) else np.array(_numeric(image), copy=True)
        return value

    def __getitem__(self, index: int) -> Any:
        if not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)):
            raise TypeError("dataset indices must be integers")
        normalized = int(index)
        if normalized < 0:
            normalized += len(self)
        if not 0 <= normalized < len(self):
            raise IndexError("dataset index out of range")
        value = self._item(normalized)
        if self.return_metadata:
            row = self.metadata.iloc[normalized].to_dict()
            return {
                "image": value,
                "sample_id": self.sample_ids[normalized],
                "subject_id": None if self.subject_ids is None else self.subject_ids[normalized],
                "session_id": None if self.session_ids is None else self.session_ids[normalized],
                "metadata": row,
            }
        if self.targets is not None:
            return value, self.targets[normalized]
        return value


@dataclass(frozen=True)
class ImageBatch:
    values: Any
    metadata: pd.DataFrame
    sample_ids: tuple[Any, ...]
    source_info: tuple[ImageInfo, ...]
    targets: Any = None

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> Any:
        return self.values[index]


def batch_images(
    images: Any,
    *,
    size: Sequence[int] | None = None,
    preprocess: bool = False,
    return_tensor: bool = True,
    **kwargs: Any,
) -> ImageBatch:
    """Load, optionally preprocess, and stack images while preserving row metadata."""
    dataset = ImageDataset(
        images,
        size=size,
        preprocess=preprocess,
        return_tensor=return_tensor,
        **kwargs,
    )
    items = [dataset[index] for index in range(len(dataset))]
    if dataset.targets is None:
        values = items
        targets = None
    else:
        values = [item[0] for item in items]
        targets = dataset.targets.copy()
    try:
        if return_tensor:
            import torch
            stacked = torch.stack(values, dim=0)
            if targets is not None:
                targets = torch.as_tensor(targets)
        else:
            stacked = np.stack(values, axis=0)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("images must have compatible shapes and types for batching") from exc
    return ImageBatch(
        values=stacked,
        metadata=dataset.metadata.copy(),
        sample_ids=dataset.sample_ids,
        source_info=dataset.inspect_all(),
        targets=targets,
    )


__all__ = [
    "ImageBatch", "ImageDataset", "ImageInfo", "PatchBatch", "augment_image",
    "batch_images", "extract_patches", "inspect_image", "normalize_image", "resize_image",
]
