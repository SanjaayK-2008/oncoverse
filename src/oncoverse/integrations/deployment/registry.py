from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...core.exceptions import ConfigurationError, RegistryError


EXPORTER_INTERFACE_VERSION = 1


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int | str, ...]
    dtype: str
    dynamic_axes: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "dynamic_axes": list(self.dynamic_axes),
        }


@dataclass
class ExportArtifact:
    format: str
    path: Path
    exporter_name: str
    exporter_version: int
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    runtime_requirements: dict[str, Any]
    limitations: list[str] = field(default_factory=list)
    export_options: dict[str, Any] = field(default_factory=dict)
    sha256: str = ""
    size_bytes: int = 0
    format_version: str = ""
    format_version_scheme: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "path": str(self.path),
            "exporter_name": self.exporter_name,
            "exporter_version": self.exporter_version,
            "inputs": [item.as_dict() for item in self.inputs],
            "outputs": [item.as_dict() for item in self.outputs],
            "runtime_requirements": self.runtime_requirements,
            "limitations": list(self.limitations),
            "export_options": self.export_options,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "format_version": self.format_version,
            "format_version_scheme": self.format_version_scheme,
        }


class DeploymentRuntime(ABC):
    """Small inference interface shared by validation and benchmarking."""

    def __init__(self, artifact: ExportArtifact):
        self.artifact = artifact
        self.closed = False

    @abstractmethod
    def predict(self, batch: Any) -> Any:
        """Run one batch and return a NumPy output tensor."""
        raise NotImplementedError

    @property
    @abstractmethod
    def providers(self) -> tuple[str, ...]:
        raise NotImplementedError

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "DeploymentRuntime":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class ModelExporter(ABC):
    """Extensible export interface.

    Implementations must reject unsupported models in ``supports`` and return a
    loadable artifact. A registry name is independent of the artifact format so
    alternative implementations of the same format can be registered.
    """

    name: str
    format: str
    file_extension: str
    interface_version = EXPORTER_INTERFACE_VERSION

    @abstractmethod
    def supports(self, model: Any, checkpoint: dict[str, Any] | None = None) -> tuple[bool, str]:
        raise NotImplementedError

    @abstractmethod
    def export(
        self,
        model: Any,
        destination: str | Path,
        *,
        sample_input: Any,
        checkpoint: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ExportArtifact:
        raise NotImplementedError

    @abstractmethod
    def load_runtime(
        self,
        artifact: ExportArtifact,
        *,
        device: str = "cpu",
        options: dict[str, Any] | None = None,
    ) -> DeploymentRuntime:
        raise NotImplementedError


class ExporterRegistry:
    def __init__(self) -> None:
        self._exporters: dict[str, ModelExporter] = {}

    def register(self, name: str, exporter: ModelExporter | None = None):
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("exporter name must be a non-empty string")
        key = name.strip().lower()

        def decorator(instance: ModelExporter) -> ModelExporter:
            if not isinstance(instance, ModelExporter):
                raise TypeError("registered exporter must implement ModelExporter")
            if not instance.format or not instance.file_extension.startswith("."):
                raise ConfigurationError("exporter must declare a format and dotted file extension")
            self._exporters[key] = instance
            return instance

        return decorator(exporter) if exporter is not None else decorator

    def unregister(self, name: str) -> None:
        try:
            del self._exporters[name.strip().lower()]
        except KeyError as exc:
            raise RegistryError(f"unknown exporter {name!r}") from exc

    def get(self, name: str) -> ModelExporter:
        try:
            return self._exporters[name.strip().lower()]
        except KeyError as exc:
            raise RegistryError(
                f"unknown exporter {name!r}; registered exporters: {self.names()}"
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._exporters)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "format": exporter.format,
                "file_extension": exporter.file_extension,
                "interface_version": exporter.interface_version,
            }
            for name, exporter in sorted(self._exporters.items())
        ]

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._exporters

    def __len__(self) -> int:
        return len(self._exporters)


_DEFAULT_REGISTRY: ExporterRegistry | None = None


def default_registry() -> ExporterRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        registry = ExporterRegistry()
        from .exporters import ONNXExporter, TorchScriptExporter

        registry.register("torchscript", TorchScriptExporter())
        registry.register("onnx", ONNXExporter())
        _DEFAULT_REGISTRY = registry
    return _DEFAULT_REGISTRY


def register_exporter(name: str, exporter: ModelExporter | None = None):
    """Register an exporter on the process-wide default registry."""
    return default_registry().register(name, exporter)


def export_model(
    model: Any,
    destination: str | Path,
    *,
    sample_input: Any,
    format: str = "torchscript",
    checkpoint: dict[str, Any] | None = None,
    registry: ExporterRegistry | None = None,
    exporter_options: dict[str, Any] | None = None,
) -> ExportArtifact:
    selected = (registry or default_registry()).get(format)
    supported, reason = selected.supports(model, checkpoint)
    if not supported:
        raise ConfigurationError(f"Exporter {format!r} does not support this model: {reason}")
    return selected.export(
        model,
        destination,
        sample_input=sample_input,
        checkpoint=checkpoint,
        options=exporter_options,
    )


__all__ = [
    "EXPORTER_INTERFACE_VERSION", "DeploymentRuntime", "ExportArtifact", "ExporterRegistry",
    "ModelExporter", "TensorSpec", "default_registry", "export_model", "register_exporter",
]
