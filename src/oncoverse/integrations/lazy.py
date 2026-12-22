from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from .registry import inspect_library, version_satisfies


class OptionalDependencyError(ImportError):
    def __init__(self, package: str, detail: str):
        self.package = package
        super().__init__(f"OncoVerse optional integration unavailable: {detail}")


class IncompatibleVersionError(OptionalDependencyError):
    pass


class DependencyImportError(OptionalDependencyError):
    pass


_MODULE_CACHE: dict[str, ModuleType] = {}
_API_CACHE: dict[tuple[str, str], Any] = {}


def require(package: str, *, min_version: str | None = None) -> ModuleType:
    status = inspect_library(package)
    if not status.available:
        raise OptionalDependencyError(
            status.spec.package,
            f"install {status.spec.package!r} to use {status.spec.purpose.lower()}.",
        )
    requirement = min_version or status.spec.min_version
    compatible = version_satisfies(status.version, requirement)
    if compatible is False:
        raise IncompatibleVersionError(
            status.spec.package,
            f"{status.spec.package} {status.version} is older than required {requirement}.",
        )
    if status.spec.package in _MODULE_CACHE:
        return _MODULE_CACHE[status.spec.package]
    try:
        module = importlib.import_module(status.spec.import_name)
    except ImportError as exc:
        raise DependencyImportError(
            status.spec.package,
            f"{status.spec.package} is present but failed to import: {exc}",
        ) from exc
    _MODULE_CACHE[status.spec.package] = module
    return module


def optional(package: str, *, min_version: str | None = None) -> ModuleType | None:
    try:
        return require(package, min_version=min_version)
    except OptionalDependencyError:
        return None


def import_api(package: str, path: str) -> Any:
    key = (package, path)
    if key in _API_CACHE:
        return _API_CACHE[key]
    target = require(package)
    try:
        for part in path.split("."):
            target = getattr(target, part)
    except AttributeError as exc:
        raise AttributeError(
            f"{package} {require(package).__version__ if hasattr(require(package), '__version__') else ''} "
            f"does not expose the required public API {path!r}."
        ) from exc
    _API_CACHE[key] = target
    return target


def clear_import_cache() -> None:
    _MODULE_CACHE.clear()
    _API_CACHE.clear()


__all__ = [
    "DependencyImportError", "IncompatibleVersionError", "OptionalDependencyError",
    "clear_import_cache", "import_api", "optional", "require",
]
