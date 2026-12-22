from __future__ import annotations

from itertools import chain
from typing import Any

import numpy as np

from ...core.exceptions import ConfigurationError, DependencyError, InferenceError, ModelError
from ...utils.device import get_device
from .files import require_dependency
from .registry import DeploymentRuntime, ExportArtifact, TensorSpec


def torch_dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def numpy_dtype_name(dtype: Any) -> str:
    return np.dtype(dtype).name


def prepare_input(sample_input: Any) -> np.ndarray:
    if hasattr(sample_input, "detach") and hasattr(sample_input, "cpu"):
        value = sample_input.detach().cpu()
        if value.dtype.__str__() == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    else:
        value = np.asarray(sample_input)
    if value.dtype.kind != "f":
        raise ModelError("deployment inputs must be real floating-point arrays or tensors")
    if value.ndim < 1 or value.shape[0] < 1 or value.size == 0:
        raise ModelError("sample input must contain a non-empty batch")
    if not np.isfinite(value).all():
        raise ModelError("sample input must contain only finite values")
    return np.ascontiguousarray(value)


def model_dtype(model: Any, torch_module: Any) -> Any:
    for value in chain(model.parameters(), model.buffers()):
        if value.is_floating_point():
            return value.dtype
    return torch_module.float32


def tensor_to_numpy(value: Any) -> np.ndarray:
    if not hasattr(value, "detach"):
        raise InferenceError("model output is not a tensor")
    array = value.detach().cpu()
    if array.dtype.__str__() == "torch.bfloat16":
        array = array.float()
    result = array.numpy()
    if result.ndim == 0:
        result = result.reshape(1)
    return np.array(result, copy=True)


def predict_torch(
    model: Any,
    batch: Any,
    *,
    device: str = "cpu",
    batch_size: int | None = None,
) -> np.ndarray:
    torch = require_dependency("torch", purpose="Torch inference")
    values = prepare_input(batch)
    if batch_size is not None and (isinstance(batch_size, bool) or int(batch_size) < 1):
        raise ValueError("batch_size must be a positive integer")
    selected = get_device(device)
    dtype = model_dtype(model, torch)
    model.to(selected)
    was_training = model.training
    model.eval()
    outputs: list[np.ndarray] = []
    size = len(values) if batch_size is None else int(batch_size)
    try:
        with torch.inference_mode():
            for start in range(0, len(values), size):
                tensor = torch.as_tensor(values[start:start + size], dtype=dtype, device=selected)
                output = model(tensor)
                if not isinstance(output, torch.Tensor):
                    raise InferenceError(
                        "built-in deployment runtimes require a single tensor output; "
                        f"got {type(output).__name__}"
                    )
                if output.ndim == 0:
                    output = output.reshape(1)
                outputs.append(tensor_to_numpy(output))
    finally:
        model.train(was_training)
    return np.concatenate(outputs, axis=0)


def make_tensor_spec(name: str, shape: tuple[int, ...], dtype: str, *, dynamic_batch: bool = True) -> TensorSpec:
    dimensions: list[int | str] = list(shape)
    axes: tuple[int, ...] = ()
    if dynamic_batch and dimensions:
        dimensions[0] = "batch"
        axes = (0,)
    return TensorSpec(name=name, shape=tuple(dimensions), dtype=dtype, dynamic_axes=axes)


def validate_runtime_output(output: Any, specs: tuple[TensorSpec, ...]) -> np.ndarray:
    values = np.asarray(output)
    if not specs:
        raise InferenceError("artifact has no declared output schema")
    spec = specs[0]
    expected_rank = len(spec.shape)
    if values.ndim != expected_rank:
        raise InferenceError(f"runtime output rank {values.ndim} does not match declared rank {expected_rank}")
    for axis, expected in enumerate(spec.shape):
        if isinstance(expected, int) and values.shape[axis] != expected:
            raise InferenceError(
                f"runtime output shape {values.shape} does not match declared shape {spec.shape}"
            )
    if values.dtype.name != spec.dtype:
        raise InferenceError(f"runtime output dtype {values.dtype.name} does not match declared {spec.dtype}")
    return values


def compare_outputs(
    reference: Any,
    candidate: Any,
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    expected = np.asarray(reference)
    actual = np.asarray(candidate)
    if not np.isfinite(atol) or atol < 0 or not np.isfinite(rtol) or rtol < 0:
        raise ValueError("atol and rtol must be finite non-negative values")
    result: dict[str, Any] = {
        "reference_shape": list(expected.shape),
        "candidate_shape": list(actual.shape),
        "reference_dtype": expected.dtype.name,
        "candidate_dtype": actual.dtype.name,
        "shape_match": expected.shape == actual.shape,
        "atol": float(atol),
        "rtol": float(rtol),
        "passed": False,
    }
    if expected.shape != actual.shape:
        result["error"] = "output shapes differ"
        return result
    if expected.dtype.kind not in "biuf" or actual.dtype.kind not in "biuf":
        result["error"] = "outputs must be numeric"
        return result
    if expected.dtype.kind in "iu" and actual.dtype.kind in "iu":
        difference = np.abs(expected.astype(np.int64) - actual.astype(np.int64))
        result.update({
            "max_absolute_error": float(difference.max()) if difference.size else 0.0,
            "mean_absolute_error": float(difference.mean()) if difference.size else 0.0,
            "reference_finite": True,
            "candidate_finite": True,
            "allclose": bool(np.array_equal(expected, actual)),
            "passed": bool(np.array_equal(expected, actual)),
        })
        return result
    left = expected.astype(np.float64)
    right = actual.astype(np.float64)
    finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
    difference = np.abs(left - right)
    denominator = np.maximum(np.abs(left), np.finfo(np.float64).tiny)
    allclose = bool(finite and np.allclose(left, right, atol=atol, rtol=rtol))
    result.update({
        "max_absolute_error": float(np.max(difference)) if difference.size else 0.0,
        "mean_absolute_error": float(np.mean(difference)) if difference.size else 0.0,
        "max_relative_error": float(np.max(difference / denominator)) if difference.size else 0.0,
        "reference_finite": bool(np.isfinite(left).all()),
        "candidate_finite": bool(np.isfinite(right).all()),
        "allclose": allclose,
        "passed": allclose,
    })
    return result


class TorchScriptRuntime(DeploymentRuntime):
    def __init__(self, artifact: ExportArtifact, *, device: str = "cpu"):
        super().__init__(artifact)
        torch = require_dependency("torch", purpose="TorchScript inference")
        selected = get_device(device)
        try:
            self.module = torch.jit.load(str(artifact.path), map_location=selected)
            self.module.eval()
        except Exception as exc:
            raise InferenceError(f"failed to load TorchScript artifact {artifact.path}: {exc}") from exc
        self.device = str(selected)
        self._providers = ("torch", self.device)

    @property
    def providers(self) -> tuple[str, ...]:
        return self._providers

    def predict(self, batch: Any) -> np.ndarray:
        if self.closed:
            raise InferenceError("runtime is closed")
        output = predict_torch(self.module, batch, device=self.device)
        return validate_runtime_output(output, self.artifact.outputs)

    def close(self) -> None:
        self.closed = True
        self.module = None


class ONNXRuntime(DeploymentRuntime):
    def __init__(self, artifact: ExportArtifact, *, device: str = "cpu", options: dict[str, Any] | None = None):
        super().__init__(artifact)
        ort = require_dependency("onnxruntime", purpose="ONNX Runtime validation and inference")
        selected = get_device(device)
        settings = dict(options or {})
        available = tuple(ort.get_available_providers())
        requested = settings.pop("providers", None)
        if requested is None:
            providers = ["CPUExecutionProvider"]
            if selected.type == "cuda":
                if "CUDAExecutionProvider" not in available:
                    raise DependencyError(
                        "CUDA ONNX inference was requested, but this onnxruntime build has no "
                        f"CUDAExecutionProvider (available: {available})."
                    )
                providers.insert(0, "CUDAExecutionProvider")
        else:
            providers = [str(item) for item in requested]
        session_options = ort.SessionOptions()
        for option, default in (("intra_op_num_threads", 1), ("inter_op_num_threads", 1)):
            value = settings.pop(option, default)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigurationError(f"{option} must be a positive integer")
            setattr(session_options, option, value)
        severity = settings.pop("log_severity_level", 3)
        if isinstance(severity, bool) or not isinstance(severity, int) or not 0 <= severity <= 4:
            raise ConfigurationError("log_severity_level must be an integer from 0 through 4")
        session_options.log_severity_level = severity
        if settings:
            raise ConfigurationError(f"unsupported ONNX Runtime options: {sorted(settings)}")
        try:
            self.session = ort.InferenceSession(
                str(artifact.path), sess_options=session_options, providers=providers
            )
        except Exception as exc:
            raise InferenceError(f"failed to create ONNX Runtime session: {exc}") from exc
        self.active_providers = tuple(self.session.get_providers())
        if selected.type == "cuda" and "CUDAExecutionProvider" not in self.active_providers:
            raise InferenceError(
                "CUDA was requested but ONNX Runtime silently fell back to "
                f"{self.active_providers}; use a CUDA-enabled onnxruntime build."
            )
        if len(self.session.get_inputs()) != 1 or len(self.session.get_outputs()) != 1:
            raise InferenceError("built-in ONNX runtime requires one input and one output")
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.device = str(selected)
        self._providers = self.active_providers

    @property
    def providers(self) -> tuple[str, ...]:
        return self._providers

    def predict(self, batch: Any) -> np.ndarray:
        if self.closed:
            raise InferenceError("runtime is closed")
        values = prepare_input(batch).astype(self.artifact.inputs[0].dtype, copy=False)
        try:
            output = self.session.run([self.output_name], {self.input_name: values})[0]
        except Exception as exc:
            raise InferenceError(f"ONNX Runtime inference failed: {exc}") from exc
        return validate_runtime_output(output, self.artifact.outputs)

    def close(self) -> None:
        self.closed = True
        self.session = None


__all__ = [
    "ONNXRuntime", "TorchScriptRuntime", "compare_outputs", "make_tensor_spec",
    "model_dtype", "numpy_dtype_name", "predict_torch", "prepare_input", "torch_dtype_name",
    "validate_runtime_output",
]
