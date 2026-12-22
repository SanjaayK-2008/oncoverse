from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import warnings

import joblib
import numpy as np
import torch

from ..core.exceptions import CheckpointError, ModelError
from ..utils.device import get_device
from ..utils.helpers import sanitize_for_json
from .base import BaseModel
from .factory import create_model
from .neural_networks import BaseNeuralModel

FORMAT_VERSION = 1


def save_checkpoint(
    model: BaseModel | BaseNeuralModel,
    path: str | Path,
    *,
    preprocessor: Any = None,
    target_encoder: Any = None,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    optimizer: Any = None,
    scheduler: Any = None,
    epoch: int | None = None,
    history: list[dict[str, Any]] | None = None,
    feature_names: list[str] | None = None,
    class_names: list[Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "oncoverse-checkpoint", "format_version": FORMAT_VERSION,
        "model_kind": getattr(model, "model_kind", type(model).__name__),
        "preprocessor": preprocessor, "target_encoder": target_encoder, "config": config or {},
        "metrics": sanitize_for_json(metrics or {}), "epoch": epoch, "history": history or [],
        "feature_names": feature_names, "class_names": class_names, "extra": extra or {},
    }
    import datetime as dt
    payload["created_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    if isinstance(model, BaseNeuralModel):
        payload.update({"model_state": model.state_dict(), "model_config": model.get_config()})
    elif isinstance(model, BaseModel):
        payload["model"] = model
    else:
        raise ModelError(f"Unsupported model type for checkpointing: {type(model).__name__}")
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    except Exception as exc:
        raise CheckpointError(f"Failed to save checkpoint {destination}: {exc}") from exc
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    metadata_path = destination.with_suffix(destination.suffix + ".json")
    metadata_path.write_text(json.dumps(sanitize_for_json({key: payload.get(key) for key in ("format_version", "model_kind", "model_config", "epoch", "metrics", "feature_names", "class_names", "created_at")}), indent=2, default=str), encoding="utf-8")
    return destination


def load_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu", strict: bool = True) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise CheckpointError(f"Checkpoint not found: {source}")
    try:
        payload = torch.load(source, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise CheckpointError(f"Failed to load checkpoint {source}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != "oncoverse-checkpoint":
        raise CheckpointError("File is not a valid OncoVerse checkpoint")
    if payload.get("model_kind") == "torch":
        config = payload.get("model_config", {})
        options = {key: value for key, value in config.items() if key not in {"model", "model_class", "input_dim", "output_dim", "task"}}
        try:
            model = create_model({"name": config.get("model", ""), "params": options}, input_dim=config.get("input_dim"), output_dim=config.get("output_dim"), task=config.get("task"))
        except Exception:
            module_name, class_name = config.get("model_class", "").rsplit(".", 1) if config.get("model_class") else ("", "")
            if not module_name:
                raise
            model_class = getattr(importlib.import_module(module_name), class_name)
            model = model_class(input_dim=config.get("input_dim"), output_dim=config.get("output_dim"), task=config.get("task"), **options)
        model.load_state_dict(payload["model_state"], strict=strict)
        model.to(map_location)
        model.eval()
        payload["model"] = model
    elif "model" in payload:
        payload["model"].eval() if hasattr(payload["model"], "eval") else None
    else:
        raise CheckpointError("Checkpoint does not contain model data")
    return payload


def restore_training_state(checkpoint: dict[str, Any], model: BaseNeuralModel, optimizer: Any, scheduler: Any = None) -> int:
    model.load_state_dict(checkpoint["model_state"])
    if "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and "scheduler_state" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    return int(checkpoint.get("epoch") or 0)


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = load_checkpoint(path)
    excluded = {"model", "model_state", "preprocessor", "target_encoder", "optimizer_state", "scheduler_state"}
    return sanitize_for_json({key: value for key, value in payload.items() if key not in excluded})
