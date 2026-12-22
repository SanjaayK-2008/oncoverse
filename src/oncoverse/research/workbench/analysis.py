"""Model introspection, activation capture, gradients, and complexity estimates."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import copy
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch
from torch import nn

from ...models.base import BaseModel
from ...models.ml_models import SklearnModel
from ...utils.helpers import sanitize_for_json
from ._utils import (
    as_float_tensor, parameter_counts, resolve_device, tensor_stats, to_numpy,
)


def _first_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, Mapping):
        for key in ("logits", "reconstruction", "latent", "features", "last_hidden_state"):
            if key in value:
                found = _first_tensor(value[key])
                if found is not None:
                    return found
        for item in value.values():
            found = _first_tensor(item)
            if found is not None:
                return found
    elif isinstance(value, (tuple, list)):
        for item in value:
            found = _first_tensor(item)
            if found is not None:
                return found
    return None


def _model_config(model: Any) -> dict[str, Any]:
    getter = getattr(model, "get_config", None)
    if callable(getter):
        try:
            return sanitize_for_json(dict(getter()))
        except (TypeError, ValueError):
            pass
    return {}


def _sklearn_estimator(model: Any) -> Any:
    if isinstance(model, SklearnModel):
        return model.estimator
    if isinstance(model, BaseModel) and hasattr(model, "estimator"):
        return model.estimator
    return model


def is_sklearn_model(model: Any) -> bool:
    return isinstance(model, SklearnModel) or (hasattr(_sklearn_estimator(model), "get_params") and not isinstance(model, nn.Module))


def summarize_model(model: Any) -> dict[str, Any]:
    """Return a JSON-safe summary for torch modules and sklearn estimators/wrappers."""
    if isinstance(model, nn.Module):
        counts = parameter_counts(model)
        dtypes: dict[str, int] = defaultdict(int)
        for parameter in model.parameters():
            dtypes[str(parameter.dtype)] += parameter.numel()
        state = model.state_dict()
        return {
            "model_type": type(model).__name__,
            "model_kind": getattr(model, "model_kind", "torch"),
            "task": getattr(model, "task", None),
            "config": _model_config(model),
            "parameters": counts,
            "parameter_dtypes": dict(dtypes),
            "state_tensors": len(state),
            "modules": len(list(model.modules())),
            "training": bool(model.training),
            "supports_probability": bool(getattr(model, "supports_probability", False)),
        }
    estimator = _sklearn_estimator(model)
    summary: dict[str, Any] = {
        "model_type": type(model).__name__,
        "estimator_type": type(estimator).__name__,
        "model_kind": getattr(model, "model_kind", "sklearn"),
        "task": getattr(model, "task", getattr(estimator, "task", None)),
        "fitted": hasattr(estimator, "n_features_in_") or hasattr(estimator, "classes_"),
        "n_features_in": getattr(estimator, "n_features_in_", getattr(model, "n_features_in_", None)),
        "parameters": {"total": None, "trainable": None, "frozen": None},
    }
    if hasattr(estimator, "get_params"):
        summary["hyperparameters"] = sanitize_for_json(estimator.get_params(deep=False))
    for name in ("n_features_in_", "n_outputs_", "classes_", "n_estimators", "n_neighbors"):
        if hasattr(estimator, name):
            summary[name] = sanitize_for_json(getattr(estimator, name))
    importances = getattr(estimator, "feature_importances_", None)
    if importances is not None:
        summary["feature_importances_available"] = True
        summary["feature_importances"] = sanitize_for_json(np.asarray(importances))
    return summary


def _resolve_layer(model: nn.Module, layer: str | nn.Module) -> nn.Module:
    if isinstance(layer, nn.Module):
        if layer not in model.modules():
            raise ValueError("layer module is not part of model")
        return layer
    if not isinstance(layer, str) or not layer:
        raise ValueError("layer must be a non-empty module name or a module in model")
    try:
        return model.get_submodule(layer)
    except (AttributeError, ModuleNotFoundError) as exc:
        raise ValueError(f"unknown layer {layer!r}") from exc


def inspect_layers(model: Any, example_input: Any = None, *, device: str | torch.device = "cpu") -> list[dict[str, Any]]:
    """Inspect named modules; optionally record input/output shapes from one forward pass."""
    if not isinstance(model, nn.Module):
        if not is_sklearn_model(model):
            raise TypeError("model must be a torch module or sklearn-compatible estimator")
        estimator = _sklearn_estimator(model)
        steps = getattr(estimator, "steps", None)
        rows = [
            {"name": name, "type": type(step).__name__, "parameters": sanitize_for_json(step.get_params(deep=False))}
            for name, step in (steps or [])
        ]
        if not rows:
            rows = [{"name": "estimator", "type": type(estimator).__name__, "parameters": sanitize_for_json(estimator.get_params(deep=False))}]
        return rows

    shapes: dict[str, dict[str, Any]] = {}
    handles = []
    modules = list(model.named_modules())
    if example_input is not None:
        selected = resolve_device(device)
        parameter = next(model.parameters(), None)
        dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32

        def make_hook(name: str):
            def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
                input_tensor = next((item for item in inputs if isinstance(item, torch.Tensor)), None)
                output_tensor = _first_tensor(output)
                shapes[name] = {
                    "input_shape": list(input_tensor.shape) if input_tensor is not None else None,
                    "output_shape": list(output_tensor.shape) if output_tensor is not None else None,
                    "output_dtype": str(output_tensor.dtype) if output_tensor is not None else None,
                }
            return hook

        try:
            for name, module in modules:
                handles.append(module.register_forward_hook(make_hook(name)))
            was_training = model.training
            model.eval()
            model.to(selected)
            try:
                with torch.no_grad():
                    value = example_input.to(selected, dtype=dtype) if isinstance(example_input, torch.Tensor) else as_float_tensor(example_input, device=selected, dtype=dtype)
                    if isinstance(value, torch.Tensor) and parameter is not None and parameter.ndim == 4 and value.ndim == 3:
                        value = value.unsqueeze(0)
                    model(value)
            finally:
                model.train(was_training)
        finally:
            for handle in handles:
                handle.remove()

    rows: list[dict[str, Any]] = []
    for name, module in modules:
        local_parameters = list(module.parameters(recurse=False))
        row: dict[str, Any] = {
            "name": name or "<root>",
            "type": type(module).__name__,
            "training": bool(module.training),
            "parameters_local": sum(item.numel() for item in local_parameters),
            "parameters_recursive": sum(item.numel() for item in module.parameters()),
            "trainable_local": sum(item.numel() for item in local_parameters if item.requires_grad),
            "parameter_shapes": {key: list(value.shape) for key, value in module.named_parameters(recurse=False)},
            "buffer_shapes": {key: list(value.shape) for key, value in module.named_buffers(recurse=False)},
            **shapes.get(name, {"input_shape": None, "output_shape": None}),
        }
        for attribute in ("in_features", "out_features", "in_channels", "out_channels", "kernel_size", "stride", "num_heads", "embed_dim"):
            if hasattr(module, attribute):
                row[attribute] = sanitize_for_json(getattr(module, attribute))
        rows.append(row)
    return rows


def estimate_memory(
    model: nn.Module,
    *,
    training: bool = True,
    optimizer: str | None = "adamw",
    activation_bytes: int | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Estimate parameter, buffer, gradient, optimizer, and supplied activation bytes.

    Optimizer state uses the common two-state float32 Adam/AdamW assumption. This is
    an estimate, not an allocator measurement; activation bytes must be measured or
    supplied by the caller.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("memory estimation requires a torch module")
    parameter_bytes = sum(item.numel() * item.element_size() for item in model.parameters())
    buffer_bytes = sum(item.numel() * item.element_size() for item in model.buffers())
    trainable_bytes = sum(item.numel() * item.element_size() for item in model.parameters() if item.requires_grad)
    gradient_bytes = trainable_bytes if training else 0
    optimizer_bytes = 0
    if training and optimizer is not None:
        if optimizer.lower() not in {"adam", "adamw"}:
            raise ValueError("optimizer must be 'adam', 'adamw', or None")
        optimizer_bytes = 2 * trainable_bytes
    activations = int(activation_bytes or 0)
    total = parameter_bytes + buffer_bytes + gradient_bytes + optimizer_bytes + activations
    return {
        "parameter_bytes": int(parameter_bytes),
        "buffer_bytes": int(buffer_bytes),
        "gradient_bytes": int(gradient_bytes),
        "optimizer_state_bytes": int(optimizer_bytes),
        "activation_bytes": activations,
        "total_bytes": int(total),
        "total_mib": float(total / (1024 ** 2)),
        "batch_size": batch_size,
        "assumptions": ["optimizer state: 2 x trainable parameter bytes", "activations: caller supplied, not measured"],
    }


@torch.no_grad()
def _activation_numel(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> int:
    del inputs
    tensor = _first_tensor(output)
    return int(tensor.numel() * tensor.element_size()) if tensor is not None else 0


def complexity_report(model: Any, example_input: Any = None, *, device: str | torch.device = "cpu", measure_activations: bool = False) -> dict[str, Any]:
    """Count forward multiply-accumulates for standard torch layers.

    Sklearn complexity is an explicit structural heuristic (tree nodes, coefficients,
    stored samples) rather than a claimed FLOP count.
    """
    if not isinstance(model, nn.Module):
        if not is_sklearn_model(model):
            raise TypeError("model must be a torch module or sklearn-compatible estimator")
        estimator = _sklearn_estimator(model)
        result: dict[str, Any] = {"model_kind": "sklearn", "estimator": type(estimator).__name__, "exact_flops": False}
        if hasattr(estimator, "estimators_"):
            trees = list(estimator.estimators_)
            nodes = [int(tree.tree_.node_count) for tree in trees if hasattr(tree, "tree_")]
            result.update({"n_estimators": len(trees), "tree_nodes": sum(nodes), "tree_leaves": sum(int(tree.tree_.n_leaves) for tree in trees if hasattr(tree, "tree_")), "heuristic_comparisons_per_sample": sum(nodes) or None})
        elif hasattr(estimator, "tree_"):
            result.update({"tree_nodes": int(estimator.tree_.node_count), "tree_leaves": int(estimator.tree_.n_leaves), "heuristic_comparisons_per_sample": int(estimator.tree_.node_count)})
        elif hasattr(estimator, "coef_"):
            result["coefficient_count"] = int(np.asarray(estimator.coef_).size)
            result["heuristic_multiply_adds_per_sample"] = int(np.asarray(estimator.coef_).size)
        elif hasattr(estimator, "_fit_X"):
            result["stored_training_samples"] = int(len(estimator._fit_X))
            result["heuristic_distance_evaluations_per_sample"] = int(len(estimator._fit_X))
        return result

    multiply_adds = 0
    layer_counts: list[dict[str, Any]] = []
    activation_bytes = 0
    handles = []

    def make_hook(name: str, module: nn.Module):
        def hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            nonlocal multiply_adds, activation_bytes
            if measure_activations:
                activation_bytes += _activation_numel(module, inputs, output)
            operations = 0
            if isinstance(module, nn.Linear):
                operations = int(module.in_features * module.out_features)
            elif isinstance(module, nn.Conv1d):
                output_tensor = _first_tensor(output)
                output_positions = int(np.prod(output_tensor.shape[2:])) if output_tensor is not None else 1
                operations = int(module.in_channels * module.out_channels * module.kernel_size[0] * output_positions)
            elif isinstance(module, nn.Conv2d):
                output_tensor = _first_tensor(output)
                output_positions = int(np.prod(output_tensor.shape[2:])) if output_tensor is not None else 1
                operations = int(module.in_channels * module.out_channels * int(np.prod(module.kernel_size)) * output_positions)
            elif isinstance(module, nn.MultiheadAttention):
                dimensions = int(module.embed_dim)
                operations = 4 * dimensions * dimensions
            if operations:
                multiply_adds += operations
                layer_counts.append({"name": name or "<root>", "type": type(module).__name__, "multiply_adds_per_sample": operations})
        return hook

    try:
        for name, module in model.named_modules():
            handles.append(module.register_forward_hook(make_hook(name, module)))
        if example_input is not None:
            selected = resolve_device(device)
            parameter = next(model.parameters(), None)
            dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
            was_training = model.training
            model.to(selected).eval()
            try:
                with torch.no_grad():
                    value = example_input.to(selected, dtype=dtype) if isinstance(example_input, torch.Tensor) else as_float_tensor(example_input, device=selected, dtype=dtype)
                    if parameter is not None and parameter.ndim == 4 and value.ndim == 3:
                        value = value.unsqueeze(0)
                    model(value)
            finally:
                model.train(was_training)
    finally:
        for handle in handles:
            handle.remove()
    counts = parameter_counts(model)
    return {
        "model_kind": "torch", "model_type": type(model).__name__,
        "parameters": counts, "multiply_adds_per_sample": multiply_adds,
        "flops_per_sample_2x_mac": 2 * multiply_adds,
        "layers": layer_counts, "measured_activation_bytes": activation_bytes if measure_activations else None,
        "exact_flops": False,
        "notes": "Counts standard Linear/Conv/MHA layers only; normalization, activation, pooling, and custom operations are excluded.",
    }


def gradient_statistics(
    model: nn.Module,
    X: Any,
    y: Any = None,
    *,
    loss_fn: Callable[[Any, Any], torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
    max_batches: int | None = None,
    zero_grad: bool = True,
    restore_gradients: bool = True,
) -> dict[str, Any]:
    """Backpropagate batches without stepping and summarize every parameter gradient."""
    if not isinstance(model, nn.Module):
        raise TypeError("gradient statistics require a torch module")
    if loss_fn is None and y is not None:
        raise ValueError("loss_fn is required when targets are supplied")
    values = as_float_tensor(X)
    if values.ndim != 2:
        raise ValueError("X must be a two-dimensional feature tensor")
    targets = None if y is None else torch.as_tensor(np.asarray(y))
    if targets is not None and targets.shape[0] != values.shape[0]:
        raise ValueError("X and y must have the same number of samples")
    selected = resolve_device(device)
    parameter = next(model.parameters(), None)
    dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
    original_gradients = {name: item.grad.detach().clone() if item.grad is not None else None for name, item in model.named_parameters()}
    aggregates = {name: {"abs_sum": 0.0, "square_sum": 0.0, "count": 0, "zeros": 0, "non_finite": 0} for name, _ in model.named_parameters()}
    model.to(selected)
    was_training = model.training
    model.train()
    total_loss = 0.0
    samples = 0
    try:
        for start in range(0, len(values), batch_size):
            if max_batches is not None and start // batch_size >= max_batches:
                break
            if zero_grad:
                model.zero_grad(set_to_none=True)
            batch = values[start:start + batch_size].to(selected, dtype=dtype)
            output = model(batch)
            if loss_fn is None:
                tensor = _first_tensor(output)
                if tensor is None:
                    raise TypeError("model output must contain a tensor for the default gradient objective")
                loss = tensor.float().square().mean()
            else:
                target = targets[start:start + batch_size].to(selected) if targets is not None else None
                loss = loss_fn(output, target)
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError("loss_fn must return a scalar tensor")
            loss.backward()
            total_loss += float(loss.detach()) * len(batch)
            samples += len(batch)
            for name, item in model.named_parameters():
                if item.grad is None:
                    continue
                gradient = item.grad.detach().float()
                row = aggregates[name]
                row["abs_sum"] += float(gradient.abs().sum())
                row["square_sum"] += float(gradient.square().sum())
                row["count"] += gradient.numel()
                row["zeros"] += int((gradient == 0).sum())
                row["non_finite"] += int((~torch.isfinite(gradient)).sum())
    finally:
        if restore_gradients:
            for name, item in model.named_parameters():
                item.grad = None if original_gradients[name] is None else original_gradients[name].to(item.device)
        model.train(was_training)
    detailed: dict[str, dict[str, Any]] = {}
    layer_totals: dict[str, dict[str, float]] = defaultdict(lambda: {"abs_sum": 0.0, "square_sum": 0.0, "count": 0, "zeros": 0, "non_finite": 0})
    for name, row in aggregates.items():
        count = row["count"]
        if count:
            row.update({
                "mean_abs": row["abs_sum"] / count,
                "rms": float(np.sqrt(row["square_sum"] / count)),
                "l2_norm": float(np.sqrt(row["square_sum"])),
            })
        else:
            row.update({"mean_abs": None, "rms": None, "l2_norm": None})
        detailed[name] = row
        layer_name = name.rsplit(".", 1)[0] if "." in name else "<root>"
        for key in ("abs_sum", "square_sum", "count", "zeros", "non_finite"):
            layer_totals[layer_name][key] += row[key]
    for row in layer_totals.values():
        count = row["count"]
        row["mean_abs"] = row["abs_sum"] / count if count else None
        row["rms"] = float(np.sqrt(row["square_sum"] / count)) if count else None
        row["l2_norm"] = float(np.sqrt(row["square_sum"]))
    return {
        "samples": samples, "loss": total_loss / max(samples, 1),
        "parameters": detailed, "layers": dict(layer_totals),
        "parameters_with_gradient": sum(1 for row in detailed.values() if row["count"]),
        "parameters_without_gradient": sum(1 for row in detailed.values() if not row["count"]),
        "total_non_finite": sum(row["non_finite"] for row in detailed.values()),
    }


class ActivationCapture:
    """Context manager that captures selected torch layer outputs for each forward."""

    def __init__(self, model: nn.Module, layers: str | nn.Module | Iterable[str | nn.Module], *, as_numpy: bool = True):
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch module")
        requested = [layers] if isinstance(layers, (str, nn.Module)) else list(layers)
        if not requested:
            raise ValueError("at least one layer must be selected")
        self.model = model
        self.targets = {self._name(layer): _resolve_layer(model, layer) for layer in requested}
        self.as_numpy = as_numpy
        self.activations: dict[str, list[Any]] = {name: [] for name in self.targets}
        self._handles = []

    def _name(self, layer: str | nn.Module) -> str:
        if isinstance(layer, str):
            return layer
        return next(name for name, module in self.model.named_modules() if module is layer)

    def _hook(self, name: str):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            tensor = _first_tensor(output)
            if tensor is None:
                raise TypeError(f"layer {name!r} did not produce a tensor")
            value = tensor.detach().cpu().clone()
            self.activations[name].append(to_numpy(value) if self.as_numpy else value)
        return hook

    def __enter__(self) -> "ActivationCapture":
        self.activations = {name: [] for name in self.targets}
        for name, module in self.targets.items():
            self._handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def summary(self) -> dict[str, dict[str, Any]]:
        return {
            name: {"calls": len(values), "shape": list(values[-1].shape), "last": tensor_stats(torch.as_tensor(values[-1]))}
            for name, values in self.activations.items()
        }


def capture_activations(
    model: nn.Module,
    X: Any,
    layers: str | nn.Module | Iterable[str | nn.Module],
    *,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Run batched inference and concatenate outputs of selected layers."""
    if not isinstance(model, nn.Module):
        raise TypeError("activation capture requires a torch module")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    values = as_float_tensor(X)
    if values.ndim != 2:
        raise ValueError("X must be a two-dimensional feature tensor")
    selected = resolve_device(device)
    parameter = next(model.parameters(), None)
    dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
    model.to(selected)
    was_training = model.training
    collected: dict[str, list[torch.Tensor]] = {}
    try:
        with ActivationCapture(model, layers, as_numpy=False) as capture:
            model.eval()
            with torch.no_grad():
                for start in range(0, len(values), batch_size):
                    capture.activations = {name: [] for name in capture.targets}
                    model(values[start:start + batch_size].to(selected, dtype=dtype))
                    for name, activations in capture.activations.items():
                        if not activations:
                            raise RuntimeError(f"selected layer {name!r} did not execute")
                        collected.setdefault(name, []).append(activations[-1])
    finally:
        model.train(was_training)
    return {name: to_numpy(torch.cat(parts, dim=0)) for name, parts in collected.items()}


def analyze_model(
    model: Any,
    X: Any = None,
    y: Any = None,
    *,
    loss_fn: Callable[[Any, Any], torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Convenience report combining summary, layers, memory, and optional gradients."""
    report: dict[str, Any] = {"summary": summarize_model(model)}
    if isinstance(model, nn.Module):
        report["layers"] = inspect_layers(model, X, device=device)
        report["memory"] = estimate_memory(model, batch_size=None if X is None else len(X))
        report["complexity"] = complexity_report(model, X, device=device, measure_activations=X is not None)
        if X is not None:
            report["gradients"] = gradient_statistics(model, X, y, loss_fn=loss_fn, device=device)
    else:
        report["layers"] = inspect_layers(model)
        report["complexity"] = complexity_report(model)
    return sanitize_for_json(report)


__all__ = [
    "ActivationCapture", "activation_capture", "analyze_model", "capture_activations",
    "complexity_report", "estimate_memory", "gradient_statistics", "inspect_layers",
    "is_sklearn_model", "summarize_model",
]


# Singular alias is convenient in notebook-style experiment configuration.
activation_capture = capture_activations
