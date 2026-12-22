from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
from types import ModuleType
from typing import Any

from .errors import HardwareDependencyError


@dataclass(frozen=True)
class DependencyStatus:
    package: str
    import_name: str
    purpose: str
    installed: bool
    importable: bool
    version: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "import_name": self.import_name,
            "purpose": self.purpose,
            "installed": self.installed,
            "importable": self.importable,
            "version": self.version,
            "detail": self.detail,
        }


def dependency_status(package: str, import_name: str, purpose: str) -> DependencyStatus:
    """Inspect a dependency without importing its module or performing I/O."""
    try:
        version = importlib.metadata.version(package)
        installed = True
    except importlib.metadata.PackageNotFoundError:
        version, installed = None, False
    try:
        importable = importlib.util.find_spec(import_name) is not None
    except (ImportError, AttributeError, ValueError):
        importable = False
    if not importable:
        detail = f"Install {package!r} to enable {purpose}."
    elif not installed:
        detail = f"{import_name!r} is importable, but distribution metadata for {package!r} is unavailable."
    else:
        detail = f"{package} {version} is available for {purpose}."
    return DependencyStatus(package, import_name, purpose, installed, importable, version, detail)


def require_dependency(package: str, import_name: str, purpose: str) -> ModuleType:
    """Import an optional dependency only at the point of use."""
    status = dependency_status(package, import_name, purpose)
    if not status.importable:
        raise HardwareDependencyError(package, purpose)
    try:
        return importlib.import_module(import_name)
    except Exception as exc:
        raise HardwareDependencyError(
            package, f"{purpose}; importing {import_name!r} failed: {type(exc).__name__}: {exc}"
        ) from exc


__all__ = ["DependencyStatus", "dependency_status", "require_dependency"]
