"""Internal validation, tensor, and checkpoint helpers for the research workbench."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch
from torch import nn

from ...core.exceptions import ConfigurationError
from ...utils.device import get_device
from ...utils.helpers import sanitize_for_json


MODULE_CHECKPOINT_FORMAT = "oncoverse.research.module.checkpoint"


def positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def finite_float(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(result) or (minimum is not None and result < minimum):
        bound = f" >= {minimum}" if minimum is not None else ""
        raise ValueError(f"{name} must be finite{bound}")
    return result


def resolve_device(device: str | torch.device | None = "cpu") -> torch.device:
    if device is None:
        device = "cpu"
    if isinstance(device, torch.device):
        selected = device
    else:
        text = str(device).lower()
        if text in {"auto", "cpu", "cuda"}:
            return get_device(text)
        try:
            selected = torch.device(text)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"unknown torch device {device!r}") from exc
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return selected


def as_float_tensor(values: Any, *, device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().to(resolve_device(device))
        if not tensor.is_floating_point():
            tensor = tensor.float()
        return tensor.to(dtype=dtype or tensor.dtype)
    try:
        array = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("inputs must be a numeric array or tensor") from exc
    if not np.isfinite(array).all():
        raise ValueError("inputs must contain only finite values")
    return torch.as_tensor(array, dtype=dtype or torch.float32, device=resolve_device(device))


def to_numpy(values: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        return tensor.numpy()
    return np.asarray(values)


def tensor_stats(values: torch.Tensor) -> dict[str, Any]:
    tensor = values.detach().float().cpu().reshape(-1)
    count = int(tensor.numel())
    if count == 0:
        return {
            "count": 0, "mean": None, "std": None, "min": None, "max": None,
            "norm": 0.0, "zeros": 0, "non_finite": 0,
        }
    return {
        "count": count,
        "mean": float(tensor.mean()),
        "std": float(tensor.std(unbiased=False)),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "norm": float(tensor.norm()),
        "zeros": int((tensor == 0).sum()),
        "non_finite": int((~torch.isfinite(tensor)).sum()),
    }


def parameter_counts(model: nn.Module) -> dict[str, int]:
    parameters = list(model.parameters())
    total = sum(parameter.numel() for parameter in parameters)
    trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "frozen": int(total - trainable)}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_module_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    history: list[dict[str, Any]] | None = None,
) -> Path:
    """Atomically save a research nn.Module with state and JSON-safe metadata."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": MODULE_CHECKPOINT_FORMAT,
        "format_version": 1,
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_config": sanitize_for_json(dict(config or {})),
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "metadata": sanitize_for_json(dict(metadata or {})),
        "epoch": epoch,
        "history": sanitize_for_json(list(history or [])),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def load_module_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"research module checkpoint not found: {source}")
    try:
        payload = torch.load(source, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise ValueError(f"failed to load research module checkpoint {source}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != MODULE_CHECKPOINT_FORMAT or payload.get("format_version") != 1:
        raise ValueError("not a supported OncoVerse research module checkpoint")
    if not isinstance(payload.get("model_state"), dict):
        raise ValueError("checkpoint has no valid model_state")
    return payload


def attach_config(model: Any, config: dict[str, Any]) -> Any:
    """Make an instance's existing get_config include registry checkpoint metadata."""
    original = getattr(model, "get_config", None)
    if not callable(original):
        return model
    merged = dict(config)

    def get_config() -> dict[str, Any]:
        result = dict(original())
        result.update(merged)
        return result

    model.get_config = get_config  # type: ignore[method-assign]
    return model


def normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("registration requires a non-empty string name")
    return name.strip().lower()


__all__ = [
    "MODULE_CHECKPOINT_FORMAT", "as_float_tensor", "attach_config", "finite_float",
    "load_module_checkpoint", "normalize_name", "parameter_counts", "positive_int",
    "resolve_device", "save_module_checkpoint", "sha256_file", "tensor_stats", "to_numpy",
]
