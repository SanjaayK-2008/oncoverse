from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ...core.exceptions import ConfigurationError, DataValidationError, ModelError
from .files import require_dependency
from .runtime import compare_outputs, predict_torch, prepare_input


@dataclass
class QuantizationReport:
    requested: str | None
    method: str | None
    applied: bool
    passed: bool
    device: str
    parity: dict[str, Any] | None
    accuracy: dict[str, Any] | None
    original_state_bytes: int
    quantized_state_bytes: int
    size_reduction_ratio: float | None
    prediction_agreement: float | None
    max_accuracy_drop: float
    limitations: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QuantizationResult:
    model: Any
    report: QuantizationReport


class Quantizer(ABC):
    """Opt-in model transformation interface with mandatory output comparison."""

    name: str
    supported_formats: tuple[str, ...] = ()

    @abstractmethod
    def quantize(
        self,
        model: Any,
        sample_input: Any,
        *,
        targets: Any = None,
        task: str | None = None,
        class_names: list[Any] | None = None,
        atol: float = 1e-4,
        rtol: float = 1e-4,
        max_accuracy_drop: float = 0.0,
    ) -> QuantizationResult:
        raise NotImplementedError


def _state_bytes(model: Any) -> int:
    total = 0
    for value in model.state_dict().values():
        if hasattr(value, "numel") and hasattr(value, "element_size"):
            total += int(value.numel() * value.element_size())
    return total


def _decisions(values: np.ndarray, task: str, output_dim: int, class_names: list[Any] | None) -> np.ndarray:
    if task == "regression":
        return values.reshape(-1)
    if output_dim == 1:
        indices = (values.reshape(-1) >= 0.0).astype(np.int64)
    else:
        indices = np.argmax(values, axis=1)
    if class_names is not None:
        if len(class_names) != (2 if output_dim == 1 else output_dim):
            raise DataValidationError("class_names do not match model output dimensions")
        return np.asarray(class_names, dtype=object)[indices]
    return indices


def _accuracy_impact(
    original: np.ndarray,
    quantized: np.ndarray,
    targets: Any,
    *,
    task: str,
    output_dim: int,
    class_names: list[Any] | None,
) -> tuple[dict[str, Any], float]:
    from sklearn import metrics as sklearn_metrics  # type: ignore

    truth = np.asarray(targets)
    if truth.ndim == 2 and truth.shape[-1] == 1:
        truth = truth.reshape(-1)
    if truth.ndim != 1 or len(truth) != len(original):
        raise DataValidationError("targets must be one-dimensional and align with sample_input rows")
    before = _decisions(original, task, output_dim, class_names)
    after = _decisions(quantized, task, output_dim, class_names)
    if task == "classification" and truth.dtype.kind in "biuf" and class_names is not None:
        numeric_names = np.asarray(class_names)
        if numeric_names.dtype.kind not in "biuf":
            # Numeric targets in OncoVerse are class indices; do not mix them
            # with display-only string class names.
            before = _decisions(original, task, output_dim, None)
            after = _decisions(quantized, task, output_dim, None)
    if task == "regression":
        if len(truth) < 2:
            raise DataValidationError("regression accuracy comparison requires at least two targets")
        baseline = float(sklearn_metrics.r2_score(truth, before))
        transformed = float(sklearn_metrics.r2_score(truth, after))
        metric = "r2"
    else:
        baseline = float(sklearn_metrics.accuracy_score(truth, before))
        transformed = float(sklearn_metrics.accuracy_score(truth, after))
        metric = "accuracy"
    return {
        "metric": metric,
        "baseline": baseline,
        "quantized": transformed,
        "delta": transformed - baseline,
        "sample_count": int(len(truth)),
    }, float(np.mean(before == after))


class DynamicQuantizer(Quantizer):
    """CPU dynamic int8 quantization for explicitly supported Torch modules."""

    name = "dynamic"
    supported_formats = ("torchscript",)

    def __init__(self, *, qconfig_spec: dict[Any, Any] | None = None, dtype: Any = None) -> None:
        self.torch = require_dependency("torch", purpose="dynamic PyTorch quantization")
        self.qconfig_spec = qconfig_spec or {self.torch.nn.Linear}
        self.dtype = dtype or self.torch.qint8

    def quantize(
        self,
        model: Any,
        sample_input: Any,
        *,
        targets: Any = None,
        task: str | None = None,
        class_names: list[Any] | None = None,
        atol: float = 1e-4,
        rtol: float = 1e-4,
        max_accuracy_drop: float = 0.0,
    ) -> QuantizationResult:
        torch = self.torch
        if not isinstance(model, torch.nn.Module):
            raise TypeError("dynamic quantization requires a torch.nn.Module")
        if next(model.parameters(), None) is not None and next(model.parameters()).device.type != "cpu":
            raise ModelError("dynamic quantization is CPU-only; export or move the model to CPU first")
        if not np.isfinite(max_accuracy_drop) or max_accuracy_drop < 0:
            raise ValueError("max_accuracy_drop must be finite and non-negative")
        values = prepare_input(sample_input)
        selected_task = str(task or getattr(model, "task", "classification")).lower()
        if selected_task not in {"classification", "regression"}:
            raise ConfigurationError("task must be classification or regression")
        output_dim = int(getattr(model, "output_dim", 0) or 0)
        original = deepcopy(model).cpu().eval()
        quantized = deepcopy(model).cpu().eval()
        limitations = [
            "Dynamic quantization is CPU-only and int8; CUDA behavior and target accelerators are not validated.",
            "Parity is measured on the supplied sample only, not on a clinical validation cohort.",
        ]
        try:
            quantized = torch.ao.quantization.quantize_dynamic(
                quantized, qconfig_spec=self.qconfig_spec, dtype=self.dtype, inplace=False
            ).eval()
        except Exception as exc:
            raise ModelError(f"dynamic quantization failed: {exc}") from exc
        quantized_dtypes = {torch.qint8, torch.quint8, torch.qint32}
        applied = any(
            "quantized" in type(module).__name__.lower()
            or "quantized" in type(module).__module__.lower()
            for module in quantized.modules()
        ) or any(
            value.dtype in quantized_dtypes
            for value in quantized.state_dict().values()
            if isinstance(value, torch.Tensor)
        )
        if not applied:
            limitations.append("No supported module was quantized; the requested transformation was not applied.")
        before = predict_torch(original, values, device="cpu")
        after = predict_torch(quantized, values, device="cpu")
        parity = compare_outputs(before, after, atol=atol, rtol=rtol)
        accuracy = None
        agreement = None
        accuracy_passed = True
        if targets is not None:
            if not output_dim:
                limitations.append("Accuracy was requested, but model.output_dim is unavailable.")
                accuracy_passed = False
            else:
                accuracy, agreement = _accuracy_impact(
                    before,
                    after,
                    targets,
                    task=selected_task,
                    output_dim=output_dim,
                    class_names=class_names,
                )
                accuracy_passed = accuracy["delta"] >= -float(max_accuracy_drop)
        else:
            limitations.append("No targets were supplied; accuracy impact was not measured.")
        original_bytes = _state_bytes(original)
        quantized_bytes = _state_bytes(quantized)
        passed = bool(applied and parity["passed"] and accuracy_passed)
        report = QuantizationReport(
            requested=self.name,
            method=f"torch.ao.quantization.quantize_dynamic({str(self.dtype)})",
            applied=applied,
            passed=passed,
            device="cpu",
            parity=parity,
            accuracy=accuracy,
            original_state_bytes=original_bytes,
            quantized_state_bytes=quantized_bytes,
            size_reduction_ratio=(quantized_bytes / original_bytes) if original_bytes else None,
            prediction_agreement=agreement,
            max_accuracy_drop=float(max_accuracy_drop),
            limitations=limitations,
        )
        return QuantizationResult(model=quantized, report=report)


_QUANTIZERS: dict[str, Quantizer] = {}


def register_quantizer(name: str, quantizer: Quantizer | None = None):
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("quantizer name must be a non-empty string")
    key = name.strip().lower()

    def decorator(instance: Quantizer) -> Quantizer:
        if not isinstance(instance, Quantizer):
            raise TypeError("registered quantizer must implement Quantizer")
        _QUANTIZERS[key] = instance
        return instance

    return decorator(quantizer) if quantizer is not None else decorator


def get_quantizer(name: str | Quantizer) -> Quantizer:
    if isinstance(name, Quantizer):
        return name
    try:
        return _QUANTIZERS[name.strip().lower()]
    except (KeyError, AttributeError) as exc:
        if name == "dynamic":
            instance = DynamicQuantizer()
            register_quantizer("dynamic", instance)
            return instance
        raise ConfigurationError(
            f"unknown quantizer {name!r}; available quantizers: {sorted(set(_QUANTIZERS) | {'dynamic'})}"
        ) from exc


__all__ = [
    "DynamicQuantizer", "QuantizationReport", "QuantizationResult", "Quantizer",
    "get_quantizer", "register_quantizer",
]
