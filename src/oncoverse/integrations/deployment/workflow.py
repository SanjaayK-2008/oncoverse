from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

import numpy as np

from ...core.exceptions import CheckpointError, ConfigurationError, DataValidationError, ModelError
from ...models.checkpoint import load_checkpoint
from ...utils.device import device_info
from .benchmark import BatchSizeOptimizer, resource_snapshot
from .compatibility import assess_edge_target, current_system_info, runtime_package_name
from .files import dependency_version, prepare_destination, safe_name, sha256_file
from .metadata import build_deployment_metadata, write_deployment_metadata
from .quantization import QuantizationReport, Quantizer, get_quantizer
from .registry import ExportArtifact, ExporterRegistry, default_registry, export_model
from .runtime import compare_outputs, predict_torch, prepare_input


@dataclass
class DeploymentReport:
    checkpoint_path: Path
    artifact: ExportArtifact | None
    metadata_path: Path | None
    metadata: dict[str, Any]
    checkpoint_validation: dict[str, Any]
    validation: dict[str, Any]
    benchmark: dict[str, Any] | None
    quantization: dict[str, Any] | None
    compatibility: dict[str, Any] | None
    passed: bool
    deployment_ready: bool
    deployment_status: str
    limitations: list[str] = field(default_factory=list)
    deployment_claimed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_path": str(self.checkpoint_path),
            "artifact": None if self.artifact is None else self.artifact.as_dict(),
            "metadata_path": None if self.metadata_path is None else str(self.metadata_path),
            "metadata": self.metadata,
            "checkpoint_validation": self.checkpoint_validation,
            "validation": self.validation,
            "benchmark": self.benchmark,
            "quantization": self.quantization,
            "compatibility": self.compatibility,
            "passed": self.passed,
            "deployment_ready": self.deployment_ready,
            "deployment_status": self.deployment_status,
            "limitations": self.limitations,
            "deployment_claimed": self.deployment_claimed,
        }


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def validate_checkpoint_payload(payload: dict[str, Any], *, source: Path | None = None) -> dict[str, Any]:
    torch = __import__("torch")
    label = str(source) if source is not None else "checkpoint"
    if not isinstance(payload, dict) or payload.get("format") != "oncoverse-checkpoint":
        raise CheckpointError(f"{label} is not an OncoVerse checkpoint")
    if payload.get("format_version") != 1:
        raise CheckpointError(f"unsupported checkpoint format_version {payload.get('format_version')!r}")
    if payload.get("model_kind") != "torch":
        raise ModelError(
            f"deployment export supports Torch checkpoints only; got model_kind={payload.get('model_kind')!r}. "
            "sklearn/tree serialization is not an edge export format."
        )
    model = payload.get("model")
    if not isinstance(model, torch.nn.Module):
        raise CheckpointError("checkpoint does not contain a reconstructed torch.nn.Module")
    state = payload.get("model_state")
    if not isinstance(state, dict) or not state:
        raise CheckpointError("checkpoint model_state is missing or empty")
    if not isinstance(payload.get("model_config"), dict):
        raise CheckpointError("checkpoint model_config is missing")
    for name in ("input_dim", "output_dim"):
        value = payload["model_config"].get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise CheckpointError(f"checkpoint model_config.{name} must be a positive integer")
    tensors = 0
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise CheckpointError(f"model_state[{name!r}] is not a tensor")
        if value.is_meta:
            raise CheckpointError(f"model_state[{name!r}] is on the meta device")
        if value.is_floating_point() or value.is_complex():
            if not bool(torch.isfinite(value).all()):
                raise CheckpointError(f"model_state[{name!r}] contains non-finite values")
        tensors += 1
    model.eval()
    parameters = list(model.parameters())
    return {
        "format": payload["format"],
        "format_version": payload["format_version"],
        "model_kind": payload["model_kind"],
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "state_tensors": tensors,
        "parameters": int(sum(item.numel() for item in parameters)),
        "trainable_parameters": int(sum(item.numel() for item in parameters if item.requires_grad)),
        "state_finite": True,
        "eval_mode": not model.training,
    }


def load_and_validate_checkpoint(
    checkpoint_path: str | Path,
    *,
    trusted_checkpoint: bool = False,
    strict: bool = True,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Load an existing OncoVerse checkpoint with explicit pickle trust.

    OncoVerse checkpoints may contain arbitrary preprocessors and are loaded by
    the core loader with ``weights_only=False``. Callers must affirm that the
    file is trusted; metadata/export artifacts themselves never use pickle.
    """
    source = Path(checkpoint_path).expanduser()
    if source.is_symlink():
        raise CheckpointError(f"refusing to load checkpoint through symlink: {source}")
    if not source.is_file():
        raise CheckpointError(f"checkpoint not found: {source}")
    if not isinstance(trusted_checkpoint, bool) or not trusted_checkpoint:
        raise CheckpointError(
            "Checkpoint loading can execute pickle data. Pass trusted_checkpoint=True only for a "
            "trusted OncoVerse checkpoint, or use export_model with an in-memory torch.nn.Module."
        )
    if not isinstance(strict, bool):
        raise ValueError("strict must be boolean")
    source = source.resolve(strict=True)
    digest = sha256_file(source)
    payload = load_checkpoint(source, map_location="cpu", strict=strict)
    report = validate_checkpoint_payload(payload, source=source)
    return payload, digest, report


@contextmanager
def _torch_threads(threads: int | None) -> Iterator[None]:
    if threads is None:
        yield
        return
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _validate_tolerance(atol: float, rtol: float) -> None:
    if not np.isfinite(atol) or atol < 0 or not np.isfinite(rtol) or rtol < 0:
        raise ValueError("atol and rtol must be finite and non-negative")


def _merge_limitations(*groups: Any) -> list[str]:
    values: list[str] = []
    for group in groups:
        if group is None:
            continue
        if isinstance(group, str):
            values.append(group)
        elif isinstance(group, dict):
            values.extend(str(item) for item in group.get("limitations", []))
        else:
            values.extend(str(item) for item in group)
    return list(dict.fromkeys(values))


def export_and_validate(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    sample_input: Any,
    *,
    export_format: str = "torchscript",
    device: str = "cpu",
    targets: Any = None,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8),
    repeats: int = 5,
    warmup: int = 1,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    memory_limit_mb: float | None = None,
    max_batch_elements: int | None = None,
    quantization: str | Quantizer | None = None,
    max_accuracy_drop: float = 0.0,
    target: str | None = None,
    target_info: dict[str, Any] | None = None,
    exporter_registry: ExporterRegistry | None = None,
    exporter_options: dict[str, Any] | None = None,
    runtime_options: dict[str, Any] | None = None,
    benchmark: bool = True,
    trusted_checkpoint: bool = False,
    strict: bool = True,
    deployment_name: str = "model",
    overwrite: bool = False,
    num_threads: int | None = None,
) -> DeploymentReport:
    """Export, numerically validate, benchmark and describe a checkpoint.

    Nothing is installed, downloaded, quantized automatically, or deployed.
    Published artifacts are written only after export/runtime parity and any
    requested benchmark and quantization checks pass.
    """
    _validate_tolerance(atol, rtol)
    repeats = _positive_int(repeats, "repeats")
    warmup = _positive_int(warmup, "warmup", minimum=0)
    if not isinstance(benchmark, bool):
        raise ValueError("benchmark must be boolean")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be boolean")
    if num_threads is not None:
        num_threads = _positive_int(num_threads, "num_threads")
    memory_limit_bytes = None
    if memory_limit_mb is not None:
        if not np.isfinite(memory_limit_mb) or memory_limit_mb <= 0:
            raise ValueError("memory_limit_mb must be positive and finite")
        memory_limit_bytes = int(float(memory_limit_mb) * 1024 * 1024)
    if max_batch_elements is not None:
        max_batch_elements = _positive_int(max_batch_elements, "max_batch_elements")
    name = safe_name(deployment_name)
    root = Path(output_dir).expanduser()
    if root.is_symlink():
        raise ValueError(f"refusing to use symlinked output directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise ValueError(f"output_dir is not a directory: {root}")
    root = root.resolve(strict=True)

    checkpoint, checkpoint_sha256, checkpoint_validation = load_and_validate_checkpoint(
        checkpoint_path, trusted_checkpoint=trusted_checkpoint, strict=strict
    )
    original_model = checkpoint["model"]
    values = prepare_input(sample_input)
    input_dim = int(checkpoint["model_config"]["input_dim"])
    if values.ndim == 2 and values.shape[1] != input_dim:
        raise DataValidationError(f"sample input has {values.shape[1]} features; checkpoint expects {input_dim}")
    feature_names = checkpoint.get("feature_names")
    if feature_names is not None and values.ndim == 2 and len(feature_names) != values.shape[1]:
        raise DataValidationError("checkpoint feature_names do not match sample input feature count")
    if targets is not None and len(np.asarray(targets)) != len(values):
        raise DataValidationError("targets must align with sample_input rows")

    registry = exporter_registry or default_registry()
    exporter = registry.get(export_format)
    final_artifact_path = prepare_destination(
        root / f"{name}{exporter.file_extension}",
        suffix=exporter.file_extension,
        overwrite=overwrite,
        root=root,
    )
    final_metadata_path = prepare_destination(
        root / f"{name}{exporter.file_extension}.metadata.json",
        suffix=".json",
        overwrite=overwrite,
        root=root,
    )
    quantization_report: QuantizationReport | None = None
    export_model_instance = original_model
    quantizer: Quantizer | None = None
    if quantization is not None:
        quantizer = get_quantizer(quantization)
        if exporter.format not in quantizer.supported_formats:
            raise ConfigurationError(
                f"quantizer {quantizer.name!r} does not support {exporter.format!r}; "
                f"supported formats: {quantizer.supported_formats}"
            )
        quantized = quantizer.quantize(
            original_model,
            values,
            targets=targets,
            task=checkpoint["model_config"].get("task"),
            class_names=checkpoint.get("class_names"),
            atol=atol,
            rtol=rtol,
            max_accuracy_drop=max_accuracy_drop,
        )
        export_model_instance = quantized.model
        quantization_report = quantized.report

    limitations = _merge_limitations(
        [
            "Numerical parity is measured on the supplied sample only; it is not clinical validation.",
            "No packages are installed and no model downloads are performed by this workflow.",
        ],
        None if quantization_report is None else quantization_report.limitations,
    )
    validation_batch_size = min(_positive_int(item, "batch_sizes entry") for item in batch_sizes)
    staging_manager = tempfile.TemporaryDirectory(prefix=".oncoverse-", dir=root)
    with _torch_threads(num_threads):
        staging = staging_manager.name
        staging_path = Path(staging)
        staged_artifact_path = staging_path / final_artifact_path.name
        staged_metadata_path = staging_path / final_metadata_path.name
        artifact = export_model(
            export_model_instance,
            staged_artifact_path,
            sample_input=values,
            format=export_format,
            checkpoint=checkpoint,
            registry=registry,
            exporter_options=exporter_options,
        )
        limitations = _merge_limitations(limitations, artifact.limitations)
        reference = predict_torch(
            original_model, values, device="cpu", batch_size=validation_batch_size
        )
        selected_runtime_options = dict(runtime_options or {})
        if exporter.format == "onnx" and num_threads is not None:
            selected_runtime_options.setdefault("intra_op_num_threads", num_threads)
        with exporter.load_runtime(artifact, device=device, options=selected_runtime_options) as runtime:
            candidate = runtime.predict(values)
            numerical = compare_outputs(reference, candidate, atol=atol, rtol=rtol)
            validation: dict[str, Any] = {
                "passed": bool(numerical["passed"]),
                "numerical": numerical,
                "device": device,
                "providers": list(runtime.providers),
                "sample_count": int(len(values)),
                "sample_input_shape": list(values.shape),
                "sample_output_shape": list(reference.shape),
                "sample_output_dtype": reference.dtype.name,
            }
            benchmark_data: dict[str, Any] | None = None
            if benchmark:
                optimization = BatchSizeOptimizer(
                    runtime,
                    batch_sizes=batch_sizes,
                    repeats=repeats,
                    warmup=warmup,
                    memory_limit_bytes=memory_limit_bytes,
                    max_batch_elements=max_batch_elements,
                ).optimize(values)
                benchmark_data = optimization.as_dict()
                limitations = _merge_limitations(limitations, optimization.limitations)
            resources = {
                "artifact_size_bytes": artifact.size_bytes,
                "artifact_sha256": artifact.sha256,
                "checkpoint_size_bytes": checkpoint_path.stat().st_size if isinstance(checkpoint_path, Path) else Path(checkpoint_path).stat().st_size,
                "device": device_info(device),
                "inference_snapshot": resource_snapshot(),
                "benchmark": None if benchmark_data is None else benchmark_data.get("resources"),
            }
            runtime_validated = bool(validation["passed"])
            compatibility_data: dict[str, Any] | None = None
            if target is not None:
                observed = current_system_info() if target_info is None else dict(target_info)
                if target_info is None:
                    package = runtime_package_name(artifact)
                    observed.update({
                        "runtime_available": True if package else None,
                        "runtime_version": dependency_version(package) if package else None,
                        "runtime_validated": runtime_validated,
                        "providers": list(runtime.providers),
                        "onnx_opset_verified": runtime_validated if artifact.format == "onnx" else None,
                    })
                compatibility = assess_edge_target(
                    artifact, target, system_info=observed, benchmark=benchmark_data, device=device
                )
                compatibility_data = compatibility.as_dict()
                limitations = _merge_limitations(limitations, compatibility.limitations)
            else:
                limitations.append("No edge target was supplied; target compatibility remains unverified.")
            if not benchmark:
                limitations.append("Inference benchmarking was explicitly disabled; latency and batch optimization were not measured.")

    quantization_data = None if quantization_report is None else quantization_report.as_dict()
    quantization_passed = quantization_report is None or quantization_report.passed
    benchmark_passed = benchmark_data is None or bool(benchmark_data.get("passed"))
    passed = bool(validation["passed"] and quantization_passed and benchmark_passed)
    if checkpoint.get("preprocessor") is not None:
        limitations.append("Checkpoint preprocessing is external to the exported graph and must be reproduced at inference time.")
    limitations = _merge_limitations(limitations)
    metadata = build_deployment_metadata(
        checkpoint_path=Path(checkpoint_path),
        checkpoint_sha256=checkpoint_sha256,
        checkpoint=checkpoint,
        checkpoint_validation=checkpoint_validation,
        artifact=artifact,
        validation=validation,
        benchmark=benchmark_data,
        quantization=quantization_data,
        compatibility=compatibility_data,
        resources=resources,
        passed=passed,
        limitations=limitations,
    )
    if passed:
        os.replace(staged_artifact_path, final_artifact_path)
        artifact.path = final_artifact_path
        write_deployment_metadata(staged_metadata_path, metadata)
        os.replace(staged_metadata_path, final_metadata_path)
        metadata_path: Path | None = final_metadata_path
        published_artifact: ExportArtifact | None = artifact
    else:
        failed_metadata_path = prepare_destination(
            root / f"{name}.failed.metadata.json", suffix=".json", overwrite=overwrite, root=root
        )
        write_deployment_metadata(failed_metadata_path, metadata)
        metadata_path = failed_metadata_path
        published_artifact = None
    staging_manager.cleanup()
    target_ready = bool(
        passed and compatibility_data is not None and compatibility_data.get("compatible") is True
    )
    if not passed:
        status = "validation_failed_not_published"
    elif target_ready:
        status = "target_compatible_not_deployed"
    elif compatibility_data is not None:
        status = "validated_artifact_target_checks_failed"
    else:
        status = "validated_artifact_not_deployed"
    return DeploymentReport(
        checkpoint_path=Path(checkpoint_path).resolve(),
        artifact=published_artifact,
        metadata_path=metadata_path,
        metadata=metadata,
        checkpoint_validation=checkpoint_validation,
        validation=validation,
        benchmark=benchmark_data,
        quantization=quantization_data,
        compatibility=compatibility_data,
        passed=passed,
        deployment_ready=target_ready,
        deployment_status=status,
        limitations=limitations,
        deployment_claimed=False,
    )


__all__ = [
    "DeploymentReport", "export_and_validate", "load_and_validate_checkpoint", "validate_checkpoint_payload",
]
