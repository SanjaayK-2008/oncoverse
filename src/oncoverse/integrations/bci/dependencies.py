"""Optional-dependency helpers for BCI adapters.

Importing this package, or any adapter module, never imports a hardware SDK.
SDKs are imported only when discovery or connection is requested.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from ...core.exceptions import DependencyError


_INSTALL_GUIDANCE: dict[str, str] = {
    "pylsl": "pip install pylsl (and the platform liblsl runtime)",
    "brainflow": "pip install brainflow",
    "serial": "pip install pyserial",
}


def require_optional(module_name: str, *, package: str | None = None) -> ModuleType:
    """Import an optional SDK or raise the core ``DependencyError``."""
    distribution = package or module_name
    guidance = _INSTALL_GUIDANCE.get(distribution, f"pip install {distribution}")
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise DependencyError(
            f"BCI adapter dependency {distribution!r} is unavailable: {exc}. "
            f"Install it with `{guidance}`."
        ) from exc


def optional_attribute(module_name: str, attribute: str, *, package: str | None = None) -> Any:
    module = require_optional(module_name, package=package)
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise DependencyError(
            f"BCI dependency {package or module_name!r} does not expose {attribute!r}; "
            "install a compatible version."
        ) from exc


__all__ = ["optional_attribute", "require_optional"]
