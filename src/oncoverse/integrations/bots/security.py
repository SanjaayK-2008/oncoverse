from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from ...core.exceptions import ConfigurationError, DataValidationError
from .errors import AuthenticationError, SensitiveDataError


_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_KEY = re.compile(r"(?:^|_)(?:token|secret|password|passwd|api_key|apikey|authorization|credential|private_key)(?:$|_)", re.IGNORECASE)
_BEARER = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_QUERY_SECRET = re.compile(r"([?&](?:token|secret|password|api_key|apikey|auth|authorization|key)=)[^&#\s]+", re.IGNORECASE)
_LABELED_SECRET = re.compile(r"\b(token|secret|password|api_key|apikey|authorization)(\s*[=:]\s*)[^\s,;]+", re.IGNORECASE)
_JSON_SECRET = re.compile(r"([\"']?(?:token|secret|password|api_key|apikey|authorization)[\"']?\s*:\s*[\"']?)[^\"'\s,}]+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
_PHONE = re.compile(r"(?<!\d)\+?\d[\d\s().-]{7,}\d(?!\d)")
_LABELED_ID = re.compile(r"\b(?:patient(?:_id)?|mrn|medical_record(?:_number)?)\s*[:#]\s*\S+", re.IGNORECASE)
_UUID = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}(?![0-9A-Fa-f])")

# Event notifications should contain summaries, not source observations. These keys
# are rejected unless both the adapter and the individual send opt in.
_SENSITIVE_KEYS = frozenset({
    "record", "records", "raw", "raw_data", "raw_records", "row", "rows",
    "patient", "patients", "patient_id", "patient_name", "mrn", "medical_record",
    "medical_record_number", "eeg", "ecg", "emg", "waveform", "waveforms",
    "signal", "signals", "sample", "samples", "feature", "features",
    "feature_values", "x", "y", "predictions", "probabilities", "image",
    "images", "dicom", "volume", "genomic_data", "genomics", "sequence",
})
_RAW_TYPE_PREFIXES = ("numpy", "torch", "tensorflow", "pandas", "polars", "scipy", "cupy")
_RAW_TYPE_NAMES = frozenset({"ndarray", "Tensor", "DataFrame", "Series", "Image"})


def is_secret_key(key: Any) -> bool:
    name = str(key).lower().replace("-", "_")
    if name.endswith("_env") or name in {"auth_header", "auth_scheme", "signature_header", "timestamp_header"}:
        return False
    if name.endswith("_configured") or name.endswith("_env_vars") or name == "credentials_configured":
        return False
    return bool(_SECRET_KEY.search(name))


def redact_text(text: str, secrets: Sequence[str] = ()) -> str:
    redacted = str(text)
    for secret in sorted((str(item) for item in secrets if str(item)), key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _BEARER.sub("[REDACTED]", redacted)
    redacted = _LABELED_SECRET.sub(r"\1\2[REDACTED]", redacted)
    redacted = _JSON_SECRET.sub(r"\1[REDACTED]", redacted)
    return _QUERY_SECRET.sub(r"\1[REDACTED]", redacted)


def redact_secrets(value: Any, secrets: Sequence[str] = ()) -> Any:
    """Return a status-safe copy without exposing configured credential values."""
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]" if is_secret_key(key) else redact_secrets(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_secrets(item, secrets) for item in value]
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, (Path, date, datetime)):
        return redact_text(str(value), secrets)
    if isinstance(value, Enum):
        return redact_text(str(value.value), secrets)
    return value


def safe_error(error: BaseException | str, secrets: Sequence[str] = ()) -> str:
    text = str(error) if not isinstance(error, BaseException) else f"{type(error).__name__}: {error}"
    return redact_text(text, secrets)


def read_env_credential(env_name: str | None, *, required: bool = True) -> str | None:
    """Read a credential by environment-variable name, never by inline value."""
    if env_name is None:
        if required:
            raise AuthenticationError("A credential environment-variable name is required")
        return None
    if not isinstance(env_name, str) or not _ENV_NAME.fullmatch(env_name):
        raise AuthenticationError("Credential environment-variable names must be valid identifiers")
    value = os.environ.get(env_name)
    if value is None or not value.strip():
        if required:
            raise AuthenticationError(f"Required credential is missing from environment variable {env_name}")
        return None
    return value.strip()


def reject_plaintext_credentials(config: Mapping[str, Any], *, path: str = "configuration") -> None:
    """Reject secret values in config; only *_env references are accepted."""
    for key, value in config.items():
        name = str(key)
        child_path = f"{path}.{name}"
        if is_secret_key(name) and value not in (None, ""):
            raise ConfigurationError(
                f"{child_path} must not contain a credential value; use an environment-variable reference instead"
            )
        if isinstance(value, Mapping):
            reject_plaintext_credentials(value, path=child_path)


def validate_endpoint(url: str, *, allow_query: bool = True) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ConfigurationError("An explicit HTTP or HTTPS endpoint is required")
    value = url.strip()
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError as exc:
        raise ConfigurationError("Integration endpoint is not a valid URL") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigurationError("Integration endpoint must be an absolute HTTP or HTTPS URL")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigurationError("Integration endpoint must not contain user-info credentials")
    if parsed.fragment:
        raise ConfigurationError("Integration endpoint must not contain a URL fragment")
    if parsed.query:
        if not allow_query:
            raise ConfigurationError("Integration endpoint must not contain query parameters")
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
            if is_secret_key(key) or key.lower() == "key":
                raise ConfigurationError("Integration endpoint must not contain credentials in query parameters")
    return value


def redacted_endpoint(url: str | None) -> str | None:
    """Expose only scheme and authority; webhook paths commonly contain secrets."""
    if not url:
        return None
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        return f"{parsed.scheme}://{host}{port}"
    except ValueError:
        return "[invalid endpoint]"


def _array_like(value: Any) -> bool:
    module = type(value).__module__.split(".", 1)[0]
    name = type(value).__name__
    return module in _RAW_TYPE_PREFIXES and (
        name in _RAW_TYPE_NAMES or (hasattr(value, "shape") and hasattr(value, "size"))
    )


def _array_size(value: Any) -> int:
    try:
        size = getattr(value, "size", None)
        if isinstance(size, int):
            return max(0, size)
        numel = getattr(value, "numel", None)
        if callable(numel):
            return max(0, int(numel()))
        shape = getattr(value, "shape", ())
        total = 1
        for dimension in shape:
            total *= max(0, int(dimension))
        return total
    except (TypeError, ValueError, OverflowError):
        return 0


def _contains_identifier(text: str) -> bool:
    if _EMAIL.search(text) or _LABELED_ID.search(text):
        return True
    uuid_spans = [match.span() for match in _UUID.finditer(text)]
    for match in _PHONE.finditer(text):
        if any(start <= match.start() and match.end() <= end for start, end in uuid_spans):
            continue
        candidate = match.group(0)
        if sum(character.isdigit() for character in candidate) >= 10 and not any(character.isalpha() for character in candidate):
            return True
    return False


def _contains_sensitive_json(value: Any, max_items: int, depth: int = 0) -> bool:
    if depth > 20:
        return False
    if isinstance(value, Mapping):
        for key, child in value.items():
            if is_secret_key(key):
                continue
            if str(key).lower().replace("-", "_") in _SENSITIVE_KEYS:
                return True
            if _contains_sensitive_json(child, max_items, depth + 1):
                return True
        return False
    if isinstance(value, list):
        if len(value) > max_items:
            return True
        if value and all(isinstance(child, Mapping) for child in value):
            return True
        if value and all(isinstance(child, list) for child in value):
            return True
        return any(_contains_sensitive_json(child, max_items, depth + 1) for child in value)
    return False


@dataclass(frozen=True)
class PayloadGuard:
    """Validate and sanitize bounded notification payloads.

    Raw records, arrays, and apparent patient identifiers are rejected by default.
    ``allow_sensitive_data`` is an explicit per-payload opt-in; configured secrets
    are always redacted and the byte limit always remains in force.
    """

    max_bytes: int = 64 * 1024
    max_array_items: int = 1_000
    max_payload_items: int = 10_000
    max_depth: int = 20

    def __post_init__(self) -> None:
        for name in ("max_bytes", "max_array_items", "max_payload_items", "max_depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigurationError(f"PayloadGuard.{name} must be a positive integer")

    def prepare(self, value: Any, *, allow_sensitive_data: bool = False, secrets: Sequence[str] = ()) -> Any:
        if not isinstance(allow_sensitive_data, bool):
            raise ConfigurationError("allow_sensitive_data must be boolean")
        state = {"items": 0, "active": set()}

        def sensitive(path: str, reason: str) -> None:
            if not allow_sensitive_data:
                raise SensitiveDataError(
                    f"Sensitive payload at {path} ({reason}); explicit sensitive-data opt-in is required"
                )

        def visit(item: Any, path: str, depth: int) -> Any:
            if depth > self.max_depth:
                raise DataValidationError(f"Payload nesting exceeds {self.max_depth} levels at {path}")
            state["items"] += 1
            if state["items"] > self.max_payload_items:
                sensitive(path, "payload item limit exceeded")
            if item is None or isinstance(item, (bool, int, str)):
                if isinstance(item, str):
                    if _contains_identifier(item):
                        sensitive(path, "possible patient identifier")
                    stripped = item.strip()
                    if stripped.startswith(("{", "[")):
                        try:
                            embedded = json.loads(stripped)
                        except (ValueError, TypeError):
                            pass
                        else:
                            if _contains_sensitive_json(embedded, self.max_array_items):
                                sensitive(path, "raw records or array embedded in text")
                    return redact_text(item, secrets)
                return item
            if isinstance(item, float):
                if not math.isfinite(item):
                    raise DataValidationError(f"Payload contains a non-finite number at {path}")
                return item
            if isinstance(item, (bytes, bytearray, memoryview)):
                sensitive(path, "binary or raw data")
                return "[REDACTED BINARY]"
            if isinstance(item, (datetime, date)):
                return item.isoformat()
            if isinstance(item, Path):
                return redact_text(str(item), secrets)
            if isinstance(item, Enum):
                return visit(item.value, path, depth + 1)
            if _array_like(item):
                sensitive(path, "array or tensor")
                if _array_size(item) > self.max_array_items:
                    sensitive(path, "large array or tensor")
                # Opt-in does not make an array JSON-safe; retain a bounded summary.
                return {"shape": list(getattr(item, "shape", ())), "items": _array_size(item)}
            if type(item).__module__.split(".", 1)[0] in _RAW_TYPE_PREFIXES and hasattr(item, "item"):
                try:
                    return visit(item.item(), path, depth + 1)
                except (TypeError, ValueError):
                    pass
            identity = id(item)
            if identity in state["active"]:
                raise DataValidationError(f"Payload contains a cycle at {path}")
            if isinstance(item, Mapping):
                state["active"].add(identity)
                try:
                    result: dict[str, Any] = {}
                    for key, child in item.items():
                        child_path = f"{path}.{key}" if path else str(key)
                        if is_secret_key(key):
                            result[str(key)] = "[REDACTED]"
                            continue
                        normalized = str(key).lower().replace("-", "_")
                        if normalized in _SENSITIVE_KEYS and child is not None:
                            sensitive(child_path, "raw or patient-level field")
                        result[str(key)] = visit(child, child_path, depth + 1)
                    return result
                finally:
                    state["active"].remove(identity)
            if isinstance(item, (list, tuple, set, frozenset)):
                state["active"].add(identity)
                try:
                    values = list(item)
                    if values and all(isinstance(child, Mapping) for child in values):
                        sensitive(path, "raw records")
                    if values and all(isinstance(child, (list, tuple)) or _array_like(child) for child in values):
                        sensitive(path, "raw rows or matrix")
                    if len(values) > self.max_array_items:
                        sensitive(path, "large sequence")
                    return [visit(child, f"{path}[{index}]", depth + 1) for index, child in enumerate(values)]
                finally:
                    state["active"].remove(identity)
            raise DataValidationError(f"Unsupported payload value of type {type(item).__name__} at {path}")

        prepared = visit(value, "$", 0)
        try:
            encoded = json.dumps(prepared, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise DataValidationError("Payload must be JSON serializable") from exc
        if len(encoded) > self.max_bytes:
            raise DataValidationError(f"Payload exceeds the {self.max_bytes}-byte delivery limit")
        return prepared


__all__ = [
    "PayloadGuard", "is_secret_key", "read_env_credential", "redact_secrets",
    "redact_text", "redacted_endpoint", "reject_plaintext_credentials", "safe_error",
    "validate_endpoint",
]
