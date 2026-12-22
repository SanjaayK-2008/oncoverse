from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np

from .conversion import concatenate_modalities
from .deep import TorchModelAdapter
from .lazy import require


def _items(modalities: Any) -> list[Any]:
    if isinstance(modalities, Mapping):
        if not modalities:
            raise ValueError("at least one modality is required")
        return list(modalities.values())
    if isinstance(modalities, (str, bytes)):
        raise TypeError("modalities must be a mapping or iterable of arrays")
    try:
        values = list(modalities)
    except TypeError as exc:
        raise TypeError("modalities must be a mapping or iterable of arrays") from exc
    if not values:
        raise ValueError("at least one modality is required")
    return values


def fuse_modalities(modalities: Any, weights: Any | None = None, axis: int = 1) -> np.ndarray:
    """Concatenate row-aligned numeric modalities with the conversion helper."""
    values = _items(modalities)
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, Integral) or not -2 <= axis <= 1:
        raise ValueError("axis must be -2, -1, 0, or 1 for two-dimensional modalities")
    scales = None
    if weights is not None:
        try:
            scales = np.asarray(weights, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("weights must be numeric") from exc
        if scales.shape != (len(values),) or not np.isfinite(scales).all():
            raise ValueError("weights must contain one finite value per modality")
    return concatenate_modalities(values, axis=int(axis), weights=scales)


def _architecture(input_dims: Any, encoders: Any) -> tuple[tuple[int, ...], tuple[Any, ...]]:
    if isinstance(input_dims, Mapping) or isinstance(encoders, Mapping):
        if not isinstance(input_dims, Mapping) or not isinstance(encoders, Mapping):
            raise TypeError("input_dims and encoders must both be mappings or both be sequences")
        if not input_dims or set(input_dims) != set(encoders):
            raise ValueError("input_dims and encoders must have the same non-empty keys")
        names = list(input_dims)
        dimensions = [input_dims[name] for name in names]
        modules = [encoders[name] for name in names]
    else:
        if isinstance(input_dims, (str, bytes)) or isinstance(encoders, (str, bytes)):
            raise TypeError("input_dims and encoders must be sequences")
        try:
            dimensions, modules = list(input_dims), list(encoders)
        except TypeError as exc:
            raise TypeError("input_dims and encoders must be sequences") from exc
    if not dimensions or len(dimensions) != len(modules):
        raise ValueError("input_dims and encoders must contain the same non-zero number of modalities")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1 for value in dimensions):
        raise ValueError("input_dims must contain positive integers")
    return tuple(int(value) for value in dimensions), tuple(modules)


def _build_model(input_dims: Any, encoders: Any, head: Any, output_dim: int) -> Any:
    torch = require("torch")
    dimensions, modules = _architecture(input_dims, encoders)
    if any(not isinstance(module, torch.nn.Module) for module in modules):
        raise TypeError("every encoder must be a torch.nn.Module")
    if isinstance(output_dim, (bool, np.bool_)) or not isinstance(output_dim, Integral) or output_dim < 1:
        raise ValueError("output_dim must be a positive integer")
    if head is None:
        head = torch.nn.LazyLinear(int(output_dim))
    elif not isinstance(head, torch.nn.Module):
        raise TypeError("head must be a torch.nn.Module or None")

    class ConcatenatedModalities(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_dims = dimensions
            self.encoders = torch.nn.ModuleList(modules)
            self.head = head

        def forward(self, values: Any) -> Any:
            if values.ndim != 2 or values.shape[1] != sum(self.input_dims):
                raise ValueError(f"inputs must have shape (samples, {sum(self.input_dims)})")
            parts = torch.split(values, self.input_dims, dim=1)
            encoded = [encoder(part).reshape(part.shape[0], -1) for encoder, part in zip(self.encoders, parts)]
            return self.head(torch.cat(encoded, dim=1))

    return ConcatenatedModalities()


class MultimodalTorchModel(TorchModelAdapter):
    """Torch adapter that encodes each fused input block before a prediction head."""

    def _input_tensor(self, batch: Any) -> Any:
        values = super()._input_tensor(batch)
        parameter = next(self.model.parameters(), None)
        if parameter is not None and values.is_floating_point():
            return values.to(dtype=parameter.dtype)
        return values

    def __init__(
        self,
        model: Any | None = None,
        *,
        input_dims: Any | None = None,
        encoders: Any | None = None,
        head: Any | None = None,
        output_dim: int = 1,
        **kwargs: Any,
    ) -> None:
        torch = require("torch")
        if model is not None and not isinstance(model, torch.nn.Module):
            if input_dims is not None:
                raise ValueError("pass a module as model or supply input_dims, not both")
            input_dims, model = model, None
        if model is None:
            if input_dims is None or encoders is None:
                raise ValueError("input_dims and encoders are required when model is not supplied")
            model = _build_model(input_dims, encoders, head, output_dim)
        elif input_dims is not None or encoders is not None or head is not None:
            raise ValueError("architecture arguments cannot be combined with model")
        super().__init__(model, **kwargs)


def create_multimodal_torch_model(
    input_dims: Any,
    encoders: Any,
    head: Any | None = None,
    *,
    output_dim: int = 1,
    **kwargs: Any,
) -> MultimodalTorchModel:
    """Build a multimodal encoder/head model and wrap it in a TorchModelAdapter."""
    return MultimodalTorchModel(
        input_dims=input_dims,
        encoders=encoders,
        head=head,
        output_dim=output_dim,
        **kwargs,
    )


fuse_features = fuse_modalities


__all__ = ["MultimodalTorchModel", "create_multimodal_torch_model", "fuse_features", "fuse_modalities"]
