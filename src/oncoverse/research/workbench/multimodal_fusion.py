"""Early/intermediate/late and attention-based multimodal research models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from ...integrations.multimodal import fuse_modalities
from ...models.neural_networks import MLP
from ._utils import positive_int


class MissingModalityError(ValueError):
    """Raised when no observed modality is available for a sample batch."""


@dataclass
class ModalityBatch:
    values: dict[str, torch.Tensor]
    masks: dict[str, torch.Tensor]
    names: tuple[str, ...]
    batch_size: int


class ModalityEncoder(nn.Module):
    """Modality-specific encoder following OncoVerse's input_dims/encoders contract."""

    def __init__(self, input_dim: int, latent_dim: int, *, hidden_dims: tuple[int, ...] | list[int] = (64, 32), dropout: float = 0.0):
        super().__init__()
        self.input_dim = positive_int(input_dim, "input_dim")
        self.latent_dim = positive_int(latent_dim, "latent_dim")
        self.network = MLP(
            self.input_dim, self.latent_dim, hidden_dims=hidden_dims, dropout=dropout,
            batch_norm=False, task="regression",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def _prepare_modalities(
    model: nn.Module,
    modalities: Any,
    masks: Any = None,
    *,
    input_dims: Mapping[str, int] | None = None,
) -> ModalityBatch:
    if input_dims is None or not input_dims:
        raise ValueError("input_dims must be a non-empty mapping")
    names = tuple(input_dims)
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
    if isinstance(modalities, torch.Tensor):
        if modalities.ndim != 2 or modalities.shape[1] != sum(input_dims.values()):
            raise ValueError(f"fused tensor must have shape (samples, {sum(input_dims.values())})")
        parts = torch.split(modalities, tuple(input_dims.values()), dim=1)
        raw: dict[str, Any] = dict(zip(names, parts))
    elif isinstance(modalities, Mapping):
        raw = {name: modalities.get(name) for name in names}
    elif isinstance(modalities, Sequence) and not isinstance(modalities, (str, bytes)):
        if len(modalities) != len(names):
            raise ValueError("modality sequence length must match input_dims")
        raw = dict(zip(names, modalities))
    else:
        raise TypeError("modalities must be a mapping, sequence, or fused tensor")
    if isinstance(masks, torch.Tensor):
        if masks.ndim != 2 or masks.shape[1] != len(names):
            raise ValueError("mask tensor must have shape (samples, number_of_modalities)")
        mask_values = dict(zip(names, masks.bool()))
    elif isinstance(masks, Mapping):
        mask_values = {name: masks.get(name) for name in names}
    elif masks is None:
        mask_values = {}
    else:
        raise TypeError("masks must be a mapping, tensor, or None")
    values: dict[str, torch.Tensor] = {}
    resolved_masks: dict[str, torch.Tensor] = {}
    batch_size: int | None = None
    for name in names:
        value = raw[name]
        mask_value = mask_values.get(name)
        if value is None:
            tensor = None
            mask = torch.zeros(batch_size or 0, dtype=torch.bool, device=device) if batch_size is not None else None
        else:
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(np.asarray(value), dtype=dtype)
            tensor = value.to(device=device, dtype=dtype)
            if tensor.ndim != 2 or tensor.shape[1] != input_dims[name]:
                raise ValueError(f"modality {name!r} must have shape (samples, {input_dims[name]})")
            if batch_size is None:
                batch_size = int(tensor.shape[0])
            elif tensor.shape[0] != batch_size:
                raise ValueError("all observed modalities must have equal sample counts")
            if mask_value is None:
                mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            else:
                mask = torch.as_tensor(mask_value, dtype=torch.bool, device=device).reshape(-1)
                if mask.numel() != batch_size:
                    raise ValueError(f"mask for {name!r} must have one boolean per sample")
                tensor = torch.where(mask[:, None], tensor, torch.zeros_like(tensor))
        if mask is None:
            continue
        if tensor is None:
            tensor = torch.zeros((batch_size or 0), input_dims[name], dtype=dtype, device=device)
        if not torch.isfinite(tensor).all():
            raise ValueError(f"observed values in modality {name!r} must be finite")
        values[name] = tensor
        resolved_masks[name] = mask
    if batch_size is None or batch_size < 1:
        raise MissingModalityError("at least one observed modality is required")
    for name in names:
        if name not in values:
            values[name] = torch.zeros(batch_size, input_dims[name], dtype=dtype, device=device)
            resolved_masks[name] = torch.zeros(batch_size, dtype=torch.bool, device=device)
    return ModalityBatch(values, resolved_masks, names, batch_size)


class EarlyFusion(nn.Module):
    """Concatenate raw modalities and availability flags before a shared MLP."""

    def __init__(self, input_dims: Mapping[str, int], output_dim: int, *, hidden_dims: tuple[int, ...] | list[int] = (128, 64), dropout: float = 0.1):
        super().__init__()
        if not input_dims:
            raise ValueError("input_dims must not be empty")
        self.input_dims = {str(name): positive_int(dim, "input dimension") for name, dim in input_dims.items()}
        self.output_dim = positive_int(output_dim, "output_dim")
        self.fusion = MLP(sum(self.input_dims.values()) + len(self.input_dims), self.output_dim, hidden_dims=hidden_dims, dropout=dropout, batch_norm=False, task="regression")

    def forward(self, modalities: Any, masks: Any = None) -> torch.Tensor:
        batch = _prepare_modalities(self, modalities, masks, input_dims=self.input_dims)
        features = torch.cat([batch.values[name] for name in batch.names], dim=1)
        flags = torch.cat([batch.masks[name].to(features.dtype)[:, None] for name in batch.names], dim=1)
        return self.fusion(torch.cat([features, flags], dim=1))


class IntermediateFusion(nn.Module):
    """Encode modalities independently, then fuse latent vectors and availability flags."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        output_dim: int,
        *,
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] | list[int] = (64,),
        encoder_dropout: float = 0.0,
        head_hidden_dims: tuple[int, ...] | list[int] = (64,),
        dropout: float = 0.1,
    ):
        super().__init__()
        if not input_dims:
            raise ValueError("input_dims must not be empty")
        self.input_dims = {str(name): positive_int(dim, "input dimension") for name, dim in input_dims.items()}
        self.latent_dim = positive_int(latent_dim, "latent_dim")
        self.output_dim = positive_int(output_dim, "output_dim")
        self.encoders = nn.ModuleDict({name: ModalityEncoder(dim, latent_dim, hidden_dims=hidden_dims, dropout=encoder_dropout) for name, dim in self.input_dims.items()})
        self.head = MLP(latent_dim * len(self.input_dims) + len(self.input_dims), output_dim, hidden_dims=head_hidden_dims, dropout=dropout, batch_norm=False, task="regression")

    def encode(self, modalities: Any, masks: Any = None) -> dict[str, torch.Tensor]:
        batch = _prepare_modalities(self, modalities, masks, input_dims=self.input_dims)
        encoded: dict[str, torch.Tensor] = {}
        for name in batch.names:
            value = self.encoders[name](batch.values[name])
            encoded[name] = torch.where(batch.masks[name][:, None], value, torch.zeros_like(value))
        return {"latents": encoded, "masks": batch.masks}

    def forward(self, modalities: Any, masks: Any = None) -> torch.Tensor:
        result = self.encode(modalities, masks)
        latents = torch.cat([result["latents"][name] for name in self.input_dims], dim=1)
        flags = torch.cat([result["masks"][name].to(latents.dtype)[:, None] for name in self.input_dims], dim=1)
        return self.head(torch.cat([latents, flags], dim=1))


class LateFusion(nn.Module):
    """Average modality-specific predictions over observed modalities only."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        output_dim: int,
        *,
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] | list[int] = (64,),
        dropout: float = 0.0,
        normalize_logits: bool = False,
    ):
        super().__init__()
        if not input_dims:
            raise ValueError("input_dims must not be empty")
        self.input_dims = {str(name): positive_int(dim, "input dimension") for name, dim in input_dims.items()}
        self.output_dim = positive_int(output_dim, "output_dim")
        self.latent_dim = positive_int(latent_dim, "latent_dim")
        self.normalize_logits = bool(normalize_logits)
        self.encoders = nn.ModuleDict({name: ModalityEncoder(dim, latent_dim, hidden_dims=hidden_dims, dropout=dropout) for name, dim in self.input_dims.items()})
        self.heads = nn.ModuleDict({name: nn.Linear(latent_dim, output_dim) for name in self.input_dims})

    def forward_with_components(self, modalities: Any, masks: Any = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch = _prepare_modalities(self, modalities, masks, input_dims=self.input_dims)
        components: dict[str, torch.Tensor] = {}
        for name in batch.names:
            latent = self.encoders[name](batch.values[name])
            logits = self.heads[name](latent)
            if self.normalize_logits:
                logits = torch.nn.functional.normalize(logits, dim=1)
            components[name] = torch.where(batch.masks[name][:, None], logits, torch.zeros_like(logits))
        stack = torch.stack(list(components.values()), dim=1)
        mask_stack = torch.stack([batch.masks[name].to(stack.dtype) for name in batch.names], dim=1)
        denominator = mask_stack.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (stack * mask_stack[:, :, None]).sum(dim=1) / denominator, components

    def forward(self, modalities: Any, masks: Any = None) -> torch.Tensor:
        return self.forward_with_components(modalities, masks)[0]


@dataclass
class CrossModalOutput:
    context: torch.Tensor
    attention_weights: torch.Tensor
    available_mask: torch.Tensor


class CrossModalAttention(nn.Module):
    """Multihead attention from one query stream to observed key/value modalities."""

    def __init__(self, embed_dim: int, *, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = positive_int(embed_dim, "embed_dim")
        self.heads = positive_int(heads, "heads")
        if self.embed_dim % self.heads:
            raise ValueError("embed_dim must be divisible by heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.attention = nn.MultiheadAttention(self.embed_dim, self.heads, dropout=dropout, batch_first=True)

    def forward(self, query: torch.Tensor, keys: Mapping[str, torch.Tensor], key_mask: Mapping[str, torch.Tensor] | None = None) -> CrossModalOutput:
        if query.ndim != 2 or query.shape[-1] != self.embed_dim or not keys:
            raise ValueError("query must be (samples, embed_dim) and keys must be non-empty")
        batch_size = query.shape[0]
        names = tuple(keys)
        key_values = []
        masks = []
        for name in names:
            value = keys[name]
            if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape != (batch_size, self.embed_dim):
                raise ValueError(f"key {name!r} must have shape ({batch_size}, {self.embed_dim})")
            key_values.append(value)
            mask_value = None if key_mask is None else key_mask.get(name)
            mask = torch.ones(batch_size, dtype=torch.bool, device=query.device) if mask_value is None else torch.as_tensor(mask_value, dtype=torch.bool, device=query.device).reshape(-1)
            if mask.numel() != batch_size:
                raise ValueError(f"key mask {name!r} must have one value per sample")
            masks.append(mask)
        available = torch.stack(masks, dim=1)
        if not available.any(dim=1).all():
            raise MissingModalityError("cross-modal attention requires at least one observed key per sample")
        keys_tensor = torch.stack(key_values, dim=1)
        context, weights = self.attention(query[:, None, :], keys_tensor, keys_tensor, key_padding_mask=~available, need_weights=True)
        return CrossModalOutput(context[:, 0, :], weights, available)


class SharedLatentFusion(nn.Module):
    """Cross-attend modality latents and expose a shared, missing-aware representation."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        output_dim: int,
        *,
        latent_dim: int = 32,
        attention_heads: int = 4,
        hidden_dims: tuple[int, ...] | list[int] = (64,),
        dropout: float = 0.0,
    ):
        super().__init__()
        if not input_dims:
            raise ValueError("input_dims must not be empty")
        self.input_dims = {str(name): positive_int(dim, "input dimension") for name, dim in input_dims.items()}
        self.latent_dim = positive_int(latent_dim, "latent_dim")
        self.output_dim = positive_int(output_dim, "output_dim")
        self.encoders = nn.ModuleDict({name: ModalityEncoder(dim, latent_dim, hidden_dims=hidden_dims, dropout=dropout) for name, dim in self.input_dims.items()})
        self.cross_attention = CrossModalAttention(latent_dim, heads=attention_heads, dropout=dropout)
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.head = nn.Linear(latent_dim, output_dim)

    def encode(self, modalities: Any, masks: Any = None) -> dict[str, Any]:
        batch = _prepare_modalities(self, modalities, masks, input_dims=self.input_dims)
        latents: dict[str, torch.Tensor] = {}
        for name in batch.names:
            value = self.encoders[name](batch.values[name])
            latents[name] = torch.where(batch.masks[name][:, None], value, torch.zeros_like(value))
        available = torch.stack([batch.masks[name] for name in batch.names], dim=1)
        latent_stack = torch.stack([latents[name] for name in batch.names], dim=1)
        counts = available.sum(dim=1, keepdim=True).clamp_min(1)
        query = (latent_stack * available[:, :, None]).sum(dim=1) / counts
        attended = self.cross_attention(query, latents, batch.masks)
        shared = self.latent_norm(query + attended.context)
        return {"latent": shared, "modality_latents": latents, "masks": batch.masks, "attention": attended}

    def forward(self, modalities: Any, masks: Any = None, *, return_latent: bool = False) -> torch.Tensor | dict[str, Any]:
        result = self.encode(modalities, masks)
        if return_latent:
            return result
        return self.head(result["latent"])


def fuse_modality_arrays(modalities: Any, weights: Any | None = None) -> np.ndarray:
    """NumPy-only early fusion delegated to the existing multimodal integration."""
    return fuse_modalities(modalities, weights=weights)


__all__ = [
    "CrossModalAttention", "CrossModalOutput", "EarlyFusion", "IntermediateFusion",
    "LateFusion", "MissingModalityError", "ModalityBatch", "ModalityEncoder",
    "SharedLatentFusion", "fuse_modality_arrays",
]
