from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import platform
import re
from typing import Any

from ...utils.device import get_memory_info
from .files import dependency_version
from .registry import ExportArtifact


@dataclass(frozen=True)
class CompatibilityCheck:
    name: str
    status: str
    expected: Any
    observed: Any
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EdgeCompatibilityReport:
    target: str
    status: str
    compatible: bool
    checks: list[CompatibilityCheck] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    deployment_claimed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "status": self.status,
            "compatible": self.compatible,
            "checks": [check.as_dict() for check in self.checks],
            "limitations": self.limitations,
            "deployment_claimed": self.deployment_claimed,
        }


_TARGETS = {
    "raspberry_pi": {
        "label": "Raspberry Pi",
        "architectures": {"aarch64", "arm64", "armv7l", "armv8l"},
        "operating_systems": {"linux"},
        "minimum_memory_bytes": 512 * 1024 * 1024,
    },
    "jetson": {
        "label": "NVIDIA Jetson",
        "architectures": {"aarch64", "arm64"},
        "operating_systems": {"linux"},
        "minimum_memory_bytes": 2 * 1024 * 1024 * 1024,
        "requires_l4t": True,
    },
    "embedded_linux": {
        "label": "Embedded Linux",
        "architectures": {"aarch64", "arm64", "armv7l", "x86_64", "amd64"},
        "operating_systems": {"linux"},
        "minimum_memory_bytes": 256 * 1024 * 1024,
    },
    "local_mini_pc": {
        "label": "Local mini PC",
        "architectures": {"x86_64", "amd64", "aarch64", "arm64"},
        "operating_systems": {"linux", "windows", "darwin"},
        "minimum_memory_bytes": 1024 * 1024 * 1024,
    },
}

_ALIASES = {
    "pi": "raspberry_pi", "raspberry-pi": "raspberry_pi", "raspberry pi": "raspberry_pi",
    "jetson": "jetson", "nvidia jetson": "jetson", "embedded": "embedded_linux",
    "embedded-linux": "embedded_linux", "embedded linux": "embedded_linux",
    "mini-pc": "local_mini_pc", "mini pc": "local_mini_pc", "local mini pc": "local_mini_pc",
    "local-mini-pc": "local_mini_pc",
}


def _version(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    match = re.match(r"\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(value))
    return tuple(int(part or 0) for part in match.groups()) if match else None


def _architecture(value: Any) -> str:
    return str(value or "").lower().replace("-", "_")


def current_system_info() -> dict[str, Any]:
    architecture = _architecture(platform.machine())
    info: dict[str, Any] = {
        "architecture": architecture,
        "operating_system": platform.system().lower(),
        "python_version": platform.python_version(),
        "available_memory_bytes": get_memory_info().get("available_bytes"),
        "cuda_available": False,
        "cuda_compute_capability": None,
        "l4t_version": None,
        "runtime_validated": False,
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_compute_capability"] = list(torch.cuda.get_device_capability(0))
    except (ImportError, RuntimeError):
        pass
    return info


def _target_key(target: str) -> str:
    key = _ALIASES.get(str(target).strip().lower().replace("_", " "), str(target).strip().lower().replace("_", " "))
    key = _ALIASES.get(key, key.replace(" ", "_"))
    if key not in _TARGETS:
        raise ValueError(f"unknown edge target {target!r}; choose from {sorted(_TARGETS)}")
    return key


def runtime_package_name(artifact: ExportArtifact) -> str | None:
    requirements = artifact.runtime_requirements or {}
    explicit = requirements.get("runtime_package")
    if isinstance(explicit, str) and explicit:
        return explicit
    if artifact.format == "torchscript" or (
        "torch" in requirements and "onnxruntime" not in requirements
    ):
        return "torch"
    if "onnxruntime" in requirements:
        return "onnxruntime"
    return None


def assess_edge_target(
    artifact: ExportArtifact,
    target: str,
    *,
    system_info: dict[str, Any] | None = None,
    benchmark: Any = None,
    device: str = "cpu",
    require_cuda: bool | None = None,
) -> EdgeCompatibilityReport:
    """Assess evidence for a target without installing or claiming deployment.

    Supplying ``system_info`` describes the target, not this host. Missing
    evidence is reported as ``unknown`` and prevents a compatible result.
    """
    profile = _TARGETS[_target_key(target)]
    observed = current_system_info() if system_info is None else dict(system_info)
    checks: list[CompatibilityCheck] = []
    limitations = [
        "Compatibility reporting does not install packages, flash a device, or deploy the artifact.",
        "Benchmarks are host-specific and must be repeated on the physical target under production load.",
        "Preprocessing, thresholds and class-label mapping are external to the exported artifact.",
    ]

    def add(name: str, passed: bool | None, expected: Any, actual: Any, detail: str) -> None:
        checks.append(CompatibilityCheck(
            name=name,
            status="pass" if passed is True else "fail" if passed is False else "unknown",
            expected=expected,
            observed=actual,
            detail=detail,
        ))

    architecture = _architecture(observed.get("architecture"))
    expected_arch = sorted(profile["architectures"])
    add(
        "architecture", None if not architecture else architecture in profile["architectures"],
        expected_arch, architecture or None,
        "A matching CPU architecture is required for the runtime wheel and artifact.",
    )
    operating_system = str(observed.get("operating_system") or "").lower()
    add(
        "operating_system", None if not operating_system else operating_system in profile["operating_systems"],
        sorted(profile["operating_systems"]), operating_system or None,
        "Target OS family must match the profile.",
    )
    python_version = _version(observed.get("python_version"))
    add(
        "python_version", None if python_version is None else python_version >= (3, 10, 0),
        ">=3.10", observed.get("python_version"),
        "OncoVerse deployment metadata targets Python 3.10 or newer.",
    )
    memory = observed.get("available_memory_bytes")
    add(
        "available_memory", None if memory is None else int(memory) >= profile["minimum_memory_bytes"],
        profile["minimum_memory_bytes"], memory,
        "Available memory must meet the target profile minimum.",
    )

    package = runtime_package_name(artifact)
    runtime_available = observed.get("runtime_available")
    if runtime_available is None and system_info is None and package is not None:
        runtime_available = importlib.util.find_spec(package) is not None
    add(
        "runtime_available", None if runtime_available is None else bool(runtime_available),
        True, runtime_available,
        f"{package or 'the exporter-declared runtime'} must be importable on the target.",
    )
    runtime_version = observed.get("runtime_version")
    if runtime_version is None and system_info is None and package is not None:
        runtime_version = dependency_version(package)
    requirements = artifact.runtime_requirements.get(package, {}) if package else {}
    minimum = requirements.get("minimum") or ("2.2" if package == "torch" else "1.17" if package == "onnxruntime" else None)
    parsed = _version(runtime_version)
    add(
        "runtime_version", None if parsed is None or minimum is None else parsed >= _version(minimum),
        f">={minimum}" if minimum else "exporter-declared minimum", runtime_version,
        "The target runtime must satisfy the minimum supported version.",
    )
    runtime_validated = observed.get("runtime_validated")
    add(
        "runtime_execution_validated", None if runtime_validated is None else bool(runtime_validated),
        True, runtime_validated,
        "A numerical inference run must have passed on the target; metadata generation alone is insufficient.",
    )

    cuda_required = bool(device == "cuda") if require_cuda is None else bool(require_cuda)
    if artifact.format == "torchscript" or cuda_required:
        cuda_available = observed.get("cuda_available")
        add(
            "cuda_available", None if cuda_available is None else bool(cuda_available),
            cuda_required, cuda_available,
            "CUDA is required only when GPU inference was requested.",
        ) if cuda_required else None
    if artifact.format == "onnx":
        providers = observed.get("providers")
        if providers is None and system_info is None:
            try:
                import onnxruntime as ort

                providers = list(ort.get_available_providers())
            except (ImportError, OSError):
                providers = None
        required_provider = "CUDAExecutionProvider" if cuda_required else "CPUExecutionProvider"
        add(
            "onnx_provider", None if providers is None else required_provider in providers,
            required_provider, providers,
            "ONNX Runtime must expose the provider required by the selected device.",
        )
        opset_verified = observed.get("onnx_opset_verified")
        add(
            "onnx_opset_verified", None if opset_verified is None else bool(opset_verified),
            True, opset_verified,
            "The target runtime must have loaded and executed the exported opset.",
        )
    if profile.get("requires_l4t"):
        l4t = observed.get("l4t_version")
        add(
            "jetson_l4t", None if not l4t else True,
            "L4T/JetPack version string", l4t,
            "Jetson deployment requires target L4T/JetPack evidence; Linux/aarch64 alone is insufficient.",
        )

    benchmark_data = benchmark.as_dict() if hasattr(benchmark, "as_dict") else benchmark
    if benchmark_data is not None:
        status = benchmark_data.get("status")
        add(
            "benchmark_passed", None if status is None else bool(benchmark_data.get("passed", status != "no_batch_passed")),
            True, status,
            "At least one batch size must complete successfully.",
        )
        resources = benchmark_data.get("resources") or {}
        memory_limit = resources.get("memory_limit_bytes")
        peak = resources.get("process_rss_peak_bytes")
        if memory_limit is not None:
            add(
                "memory_budget", None if peak is None else int(peak) <= int(memory_limit),
                int(memory_limit), peak,
                "Observed peak process RSS must remain within the requested benchmark budget.",
            )
    if any(check.status == "fail" for check in checks):
        status = "incompatible"
    elif any(check.status == "unknown" for check in checks):
        status = "unverified"
    else:
        status = "compatible"
    compatible = status == "compatible"
    return EdgeCompatibilityReport(
        target=profile["label"], status=status, compatible=compatible,
        checks=checks, limitations=limitations, deployment_claimed=False,
    )


__all__ = [
    "CompatibilityCheck", "EdgeCompatibilityReport", "assess_edge_target", "current_system_info",
    "runtime_package_name",
]
