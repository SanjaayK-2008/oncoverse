from __future__ import annotations

from dataclasses import asdict, dataclass
import platform
import sys
from typing import Any

from .lazy import OptionalDependencyError, require
from .registry import inspect_library


@dataclass(frozen=True)
class DeviceInfo:
    framework: str
    device: str
    available: bool
    details: dict[str, Any]


def detect_device(framework: str = "torch", requested: str = "auto") -> DeviceInfo:
    requested = requested.lower()
    if framework == "torch":
        torch = require("torch")
        cuda = bool(torch.cuda.is_available())
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        xpu = bool(getattr(torch, "xpu", None) and torch.xpu.is_available())
        selected = "cpu"
        if requested == "auto":
            selected = "cuda" if cuda else "mps" if mps else "xpu" if xpu else "cpu"
        elif requested not in {"cpu", "cuda", "mps", "xpu"}:
            raise ValueError("requested must be 'auto', 'cpu', 'cuda', 'mps' or 'xpu'")
        else:
            selected = requested
        available = selected == "cpu" or {"cuda": cuda, "mps": mps, "xpu": xpu}.get(selected, False)
        if not available:
            raise RuntimeError(f"PyTorch device {selected!r} is unavailable on this system")
        return DeviceInfo("torch", selected, available, {"cuda": cuda, "mps": mps, "xpu": xpu, "cuda_version": torch.version.cuda, "cudnn": torch.backends.cudnn.version()})
    if framework in {"tensorflow", "keras"}:
        module = require("tensorflow")
        devices = module.config.list_physical_devices("GPU")
        selected = "gpu" if requested == "auto" and devices else "cpu"
        if requested not in {"auto", "cpu", "gpu"}:
            raise ValueError("TensorFlow requested device must be 'auto', 'cpu' or 'gpu'")
        if selected == "gpu" and not devices:
            raise RuntimeError("TensorFlow GPU is unavailable on this system")
        return DeviceInfo(framework, selected, selected == "cpu" or bool(devices), {"gpu_devices": [device.name for device in devices]})
    raise ValueError("framework must be 'torch', 'tensorflow' or 'keras'")


def check_deep_learning() -> dict[str, Any]:
    report: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "frameworks": {}}
    for package in ("torch", "torchvision", "tensorflow", "keras", "timm", "transformers", "torchmetrics"):
        status = inspect_library(package)
        framework_report = {"available": status.available, "version": status.version, "compatible": status.compatible}
        if status.available:
            try:
                module = require(package)
                framework_report["importable"] = True
                if package == "torch":
                    framework_report.update(asdict(detect_device()))
                elif package == "tensorflow":
                    framework_report.update(asdict(detect_device("tensorflow")))
            except (OptionalDependencyError, RuntimeError) as exc:
                framework_report.update({"importable": False, "error": str(exc)})
        report["frameworks"][package] = framework_report
    return report


def check_compatibility() -> dict[str, Any]:
    return {"deep_learning": check_deep_learning()}


__all__ = ["DeviceInfo", "check_compatibility", "check_deep_learning", "detect_device"]
