from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ...core.exceptions import ConfigurationError, DependencyError, ModelError
from .files import (
    atomic_artifact,
    dependency_version,
    json_safe,
    require_dependency,
    sha256_file,
)
from .registry import ExportArtifact, ModelExporter, TensorSpec
from .runtime import (
    ONNXRuntime,
    TorchScriptRuntime,
    make_tensor_spec,
    model_dtype,
    prepare_input,
    torch_dtype_name,
)


def _check_options(options: dict[str, Any] | None, allowed: set[str], exporter: str) -> dict[str, Any]:
    values = dict(options or {})
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ConfigurationError(f"unsupported {exporter} export options: {unknown}")
    return values


def _artifact(
    *,
    format_name: str,
    path: Path,
    exporter: ModelExporter,
    inputs: tuple[TensorSpec, ...],
    outputs: tuple[TensorSpec, ...],
    requirements: dict[str, Any],
    options: dict[str, Any],
    limitations: list[str],
    format_version: str,
    format_version_scheme: str,
) -> ExportArtifact:
    return ExportArtifact(
        format=format_name,
        path=path,
        exporter_name=exporter.name,
        exporter_version=exporter.interface_version,
        inputs=inputs,
        outputs=outputs,
        runtime_requirements=requirements,
        export_options=json_safe(options),
        limitations=list(limitations),
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        format_version=format_version,
        format_version_scheme=format_version_scheme,
    )


class TorchScriptExporter(ModelExporter):
    name = "torchscript"
    format = "torchscript"
    file_extension = ".torchscript"

    def supports(self, model: Any, checkpoint: dict[str, Any] | None = None) -> tuple[bool, str]:
        torch = require_dependency("torch", purpose="TorchScript export")
        if checkpoint is not None and checkpoint.get("model_kind") != "torch":
            return False, f"checkpoint model_kind is {checkpoint.get('model_kind')!r}, not 'torch'"
        if not isinstance(model, torch.nn.Module):
            return False, f"TorchScript requires torch.nn.Module, got {type(model).__name__}"
        if getattr(model, "model_kind", "torch") == "sklearn":
            return False, "sklearn and tree estimators are not Torch modules and are not supported"
        return True, "single floating tensor input and single tensor output; trace/script compatibility is checked during export"

    def export(
        self,
        model: Any,
        destination: str | Path,
        *,
        sample_input: Any,
        checkpoint: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ExportArtifact:
        torch = require_dependency("torch", purpose="TorchScript export")
        settings = _check_options(options, {"mode", "strict", "check_trace", "dynamic_batch"}, self.name)
        mode = str(settings.get("mode", "trace")).lower()
        if mode not in {"trace", "script"}:
            raise ConfigurationError("TorchScript mode must be 'trace' or 'script'")
        strict = settings.get("strict", True)
        check_trace = settings.get("check_trace", True)
        dynamic_batch = settings.get("dynamic_batch", True)
        if not isinstance(strict, bool) or not isinstance(check_trace, bool) or not isinstance(dynamic_batch, bool):
            raise ConfigurationError("strict, check_trace and dynamic_batch must be boolean")
        supported, reason = self.supports(model, checkpoint)
        if not supported:
            raise ModelError(reason)

        values = prepare_input(sample_input)
        dtype = model_dtype(model, torch)
        dtype_name = torch_dtype_name(dtype)
        if dtype_name != "bfloat16":
            values = values.astype(np.dtype(dtype_name), copy=False)
        example_values = values if not dynamic_batch else values[:1]
        example = torch.as_tensor(example_values, dtype=dtype, device="cpu")
        original_device = next(model.parameters(), None)
        original_device = original_device.device if original_device is not None else torch.device("cpu")
        was_training = model.training
        limitations = [
            "TorchScript is self-contained for the exported graph, but custom Python operators are not portable.",
            "The artifact emits raw model outputs (for example logits); decision thresholds and probability conversion remain external.",
        ]
        model.to("cpu")
        model.eval()
        try:
            if mode == "trace":
                traced = torch.jit.trace(model, example, strict=strict, check_trace=check_trace)
                limitations.append("The graph was traced with one example; data-dependent control flow is not validated for unseen inputs.")
            else:
                traced = torch.jit.script(model)
                traced.eval()
            with torch.inference_mode():
                output = traced(example)
            if not isinstance(output, torch.Tensor):
                raise ModelError(
                    "TorchScript export requires a single tensor output; "
                    f"the model returned {type(output).__name__}"
                )
            if not torch.isfinite(output).all():
                raise ModelError("TorchScript example output contains non-finite values")
            with atomic_artifact(Path(destination)) as temporary:
                torch.jit.save(traced, str(temporary))
        except (ModelError, ConfigurationError):
            raise
        except Exception as exc:
            raise ModelError(f"TorchScript export failed for {type(model).__name__}: {exc}") from exc
        finally:
            model.to(original_device)
            model.train(was_training)

        path = Path(destination).resolve()
        inputs = (make_tensor_spec("input", tuple(values.shape), torch_dtype_name(dtype), dynamic_batch=dynamic_batch),)
        outputs = (
            make_tensor_spec(
                "output",
                tuple(output.shape),
                torch_dtype_name(output.dtype),
                dynamic_batch=dynamic_batch,
            ),
        )
        torch_version = dependency_version("torch") or "unknown"
        requirements = {
            "torch": {
                "required": True,
                "version": torch_version,
                "minimum": "2.2",
                "note": "Use the same PyTorch major version for portable operator compatibility.",
            },
            "cuda": {"required": False, "optional_for_inference": True},
        }
        export_settings = {**settings, "example_input_shape": list(example_values.shape)}
        return _artifact(
            format_name=self.format,
            path=path,
            exporter=self,
            inputs=inputs,
            outputs=outputs,
            requirements=requirements,
            options=export_settings,
            limitations=limitations,
            format_version=torch_version,
            format_version_scheme="producer-torch-version",
        )

    def load_runtime(
        self,
        artifact: ExportArtifact,
        *,
        device: str = "cpu",
        options: dict[str, Any] | None = None,
    ) -> TorchScriptRuntime:
        if options:
            raise ConfigurationError(f"unsupported TorchScript runtime options: {sorted(options)}")
        return TorchScriptRuntime(artifact, device=device)


class ONNXExporter(ModelExporter):
    name = "onnx"
    format = "onnx"
    file_extension = ".onnx"

    def supports(self, model: Any, checkpoint: dict[str, Any] | None = None) -> tuple[bool, str]:
        torch = require_dependency("torch", purpose="ONNX export")
        if checkpoint is not None and checkpoint.get("model_kind") != "torch":
            return False, f"checkpoint model_kind is {checkpoint.get('model_kind')!r}, not 'torch'"
        if not isinstance(model, torch.nn.Module):
            return False, f"ONNX export requires torch.nn.Module, got {type(model).__name__}"
        if getattr(model, "model_kind", "torch") == "sklearn":
            return False, "sklearn/tree ONNX conversion is not implemented by this exporter"
        return True, "single floating tensor input/output; unsupported operators fail export rather than being approximated"

    def export(
        self,
        model: Any,
        destination: str | Path,
        *,
        sample_input: Any,
        checkpoint: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ExportArtifact:
        torch = require_dependency("torch", purpose="ONNX export")
        onnx = require_dependency("onnx", purpose="ONNX export and graph checking")
        settings = _check_options(options, {"opset", "dynamic_batch", "do_constant_folding"}, self.name)
        opset = settings.get("opset", 17)
        dynamic_batch = settings.get("dynamic_batch", True)
        constant_folding = settings.get("do_constant_folding", True)
        if isinstance(opset, bool) or not isinstance(opset, (int, np.integer)) or not 13 <= int(opset) <= 23:
            raise ConfigurationError("opset must be an integer from 13 through 23")
        if not isinstance(dynamic_batch, bool) or not isinstance(constant_folding, bool):
            raise ConfigurationError("dynamic_batch and do_constant_folding must be boolean")
        supported, reason = self.supports(model, checkpoint)
        if not supported:
            raise ModelError(reason)

        values = prepare_input(sample_input)
        dtype = model_dtype(model, torch)
        dtype_name = torch_dtype_name(dtype)
        if dtype_name == "bfloat16":
            raise ModelError("ONNX exporter does not support bfloat16 model inputs; use a float32/float16 model")
        np_dtype = np.dtype(dtype_name)
        example_values = values if not dynamic_batch else values[:1]
        example = torch.as_tensor(example_values.astype(np_dtype, copy=False), dtype=dtype, device="cpu")
        original_device = next(model.parameters(), None)
        original_device = original_device.device if original_device is not None else torch.device("cpu")
        was_training = model.training
        model.to("cpu")
        model.eval()
        try:
            with torch.inference_mode():
                eager_output = model(example)
            if not isinstance(eager_output, torch.Tensor):
                raise ModelError(
                    "ONNX export requires a single tensor output; "
                    f"the model returned {type(eager_output).__name__}"
                )
            if not torch.isfinite(eager_output).all():
                raise ModelError("ONNX example output contains non-finite values")
            with atomic_artifact(Path(destination)) as temporary:
                torch.onnx.export(
                    model,
                    example,
                    str(temporary),
                    export_params=True,
                    opset_version=int(opset),
                    do_constant_folding=constant_folding,
                    input_names=["input"],
                    output_names=["output"],
                    dynamic_axes=(
                        {"input": {0: "batch"}, "output": {0: "batch"}} if dynamic_batch else None
                    ),
                    dynamo=False,
                )
            graph = onnx.load(str(Path(destination).resolve()))
            onnx.checker.check_model(graph)
        except (ModelError, ConfigurationError, DependencyError):
            raise
        except Exception as exc:
            raise ModelError(f"ONNX export/check failed for {type(model).__name__}: {exc}") from exc
        finally:
            model.to(original_device)
            model.train(was_training)

        try:
            if len(graph.graph.input) != 1 or len(graph.graph.output) != 1:
                raise ModelError("ONNX exporter requires exactly one graph input and one graph output")
            input_graph = graph.graph.input[0]
            output_graph = graph.graph.output[0]
            input_shape = tuple(
                dimension.dim_value if dimension.HasField("dim_value") else (dimension.dim_param or "dynamic")
                for dimension in input_graph.type.tensor_type.shape.dim
            )
            output_shape = tuple(
                dimension.dim_value if dimension.HasField("dim_value") else (dimension.dim_param or "dynamic")
                for dimension in output_graph.type.tensor_type.shape.dim
            )
            dtype_converter = getattr(onnx.helper, "tensor_dtype_to_np_dtype", None)
            if dtype_converter is None:
                dtype_converter = getattr(onnx.helper, "tensor_dtype_to_numpy_dtype")
            input_dtype = np.dtype(dtype_converter(input_graph.type.tensor_type.elem_type)).name
            output_dtype = np.dtype(dtype_converter(output_graph.type.tensor_type.elem_type)).name
        except Exception as exc:
            raise ModelError(f"exported ONNX graph has an unsupported schema: {exc}") from exc
        path = Path(destination).resolve()
        inputs = (TensorSpec("input", input_shape, input_dtype, (0,) if dynamic_batch else ()),)
        outputs = (TensorSpec("output", output_shape, output_dtype, (0,) if dynamic_batch else ()),)
        requirements = {
            "onnx": {"required_for_export": True, "version": dependency_version("onnx")},
            "onnxruntime": {
                "required_for_inference": True,
                "version": dependency_version("onnxruntime"),
                "minimum": "1.17",
                "providers": ["CPUExecutionProvider"],
                "cuda": {"optional": True, "provider": "CUDAExecutionProvider"},
                "opset": int(opset),
            },
            "torch": {"required_for_export": True, "version": dependency_version("torch"), "minimum": "2.2"},
        }
        limitations = [
            "ONNX graph checking is not proof that every target ONNX Runtime supports every operator or opset.",
            "The artifact emits raw model outputs; preprocessing, thresholds and class-label mapping remain external.",
        ]
        return _artifact(
            format_name=self.format,
            path=path,
            exporter=self,
            inputs=inputs,
            outputs=outputs,
            requirements=requirements,
            options={**settings, "example_input_shape": list(example_values.shape), "input_name": "input", "output_name": "output"},
            limitations=limitations,
            format_version=str(int(opset)),
            format_version_scheme="onnx-opset",
        )

    def load_runtime(
        self,
        artifact: ExportArtifact,
        *,
        device: str = "cpu",
        options: dict[str, Any] | None = None,
    ) -> ONNXRuntime:
        return ONNXRuntime(artifact, device=device, options=options)


__all__ = ["ONNXExporter", "TorchScriptExporter"]
