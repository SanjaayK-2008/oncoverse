from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator

import numpy as np

from ...core.exceptions import DependencyError


def dependency_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        try:
            return getattr(importlib.import_module(package), "__version__", None)
        except (ImportError, OSError):
            return None


def require_dependency(package: str, *, purpose: str) -> Any:
    """Import an optional deployment dependency or raise OncoVerse's error type."""
    try:
        module = importlib.import_module(package)
    except (ImportError, OSError) as exc:
        raise DependencyError(
            f"{package} is required for {purpose} but is unavailable. "
            f"Install a compatible {package} build separately; OncoVerse does not install it automatically."
        ) from exc
    return module


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip(".-")
    if not name or name in {".", ".."}:
        raise ValueError("deployment name must contain a letter or digit")
    return name[:120]


def prepare_destination(
    destination: str | Path,
    *,
    suffix: str | None = None,
    overwrite: bool = False,
    root: str | Path | None = None,
) -> Path:
    """Resolve an output path, rejecting traversal and existing symlinks/files."""
    raw_path = Path(destination).expanduser()
    if raw_path.is_symlink():
        raise ValueError(f"refusing to write through symlink: {raw_path}")
    path = raw_path.resolve(strict=False)
    if suffix is not None and path.suffix.lower() != suffix.lower():
        raise ValueError(f"destination must use the {suffix} suffix")
    if root is not None:
        boundary = Path(root).expanduser().resolve(strict=False)
        try:
            path.relative_to(boundary)
        except ValueError as exc:
            raise ValueError("destination must remain inside the deployment output directory") from exc
    if path.is_symlink():
        raise ValueError(f"refusing to write through symlink: {path}")
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"deployment artifact already exists: {path}")
        if not path.is_file():
            raise ValueError(f"deployment destination is not a regular file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError(f"refusing to write through symlinked directory: {path.parent}")
    return path


@contextmanager
def atomic_artifact(path: str | Path, *, overwrite: bool = False) -> Iterator[Path]:
    """Publish a completed file atomically and remove partial output on failure."""
    destination = prepare_destination(path, overwrite=overwrite)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        yield temporary
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise ValueError("export produced an empty artifact")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def json_safe(value: Any) -> Any:
    """Convert deployment metadata to strict JSON values without executing code."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.dtype):
        return str(value)
    if isinstance(value, (Path, os.PathLike)):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value, key=str)]
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__name__)}".lstrip(".")
    return str(value)


def write_json_atomic(path: str | Path, value: Any, *, overwrite: bool = False) -> Path:
    destination = prepare_destination(path, suffix=".json", overwrite=overwrite)
    text = json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with atomic_artifact(destination, overwrite=overwrite) as temporary:
        temporary.write_text(text, encoding="utf-8")
    return destination


def read_json(path: str | Path) -> Any:
    source = Path(path).expanduser()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"metadata must be a regular non-symlink file: {source}")
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "atomic_artifact", "dependency_version", "json_safe", "prepare_destination",
    "read_json", "require_dependency", "safe_name", "sha256_file", "write_json_atomic",
]
