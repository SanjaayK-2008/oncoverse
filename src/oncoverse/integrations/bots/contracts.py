from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
import math
import threading
import time
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from ...core.exceptions import ConfigurationError, DataValidationError
from .errors import (
    AdapterConfigurationError, AdapterConnectionError, DeliveryError, RateLimitError,
    SensitiveDataError,
)
from .security import PayloadGuard, redact_secrets, safe_error


@dataclass(frozen=True)
class DeliveryResult:
    destination: str
    success: bool = False
    status: str = "pending"
    event_id: str | None = None
    event_type: str | None = None
    message_id: str | None = None
    remote_id: str | None = None
    attempts: int = 0
    status_code: int | None = None
    error: str | None = None
    retry_after: float | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now().astimezone())
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = {
            "destination": self.destination, "success": self.success, "status": self.status,
            "event_id": self.event_id, "event_type": self.event_type,
            "message_id": self.message_id, "remote_id": self.remote_id,
            "attempts": self.attempts, "status_code": self.status_code,
            "error": self.error, "retry_after": self.retry_after,
            "timestamp": self.timestamp.isoformat(), "metadata": dict(self.metadata),
        }
        return redact_secrets(value)


@dataclass(frozen=True)
class BotMessage:
    text: str
    recipient: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    event_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise DataValidationError("Message text must be a non-empty string")
        if self.recipient is not None and (not isinstance(self.recipient, str) or not self.recipient.strip()):
            raise DataValidationError("Message recipient must be a non-empty string or None")
        if not isinstance(self.metadata, Mapping):
            raise DataValidationError("Message metadata must be a mapping")
        if self.event_id is not None and (not isinstance(self.event_id, str) or not self.event_id.strip()):
            raise DataValidationError("Message event_id must be a non-empty string or None")
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text, "recipient": self.recipient,
            "metadata": dict(self.metadata), "event_id": self.event_id,
        }


@dataclass(frozen=True)
class RateLimitConfig:
    max_calls: int = 30
    period_seconds: float = 60.0

    def __post_init__(self) -> None:
        if isinstance(self.max_calls, bool) or not isinstance(self.max_calls, int) or self.max_calls < 1:
            raise ConfigurationError("Rate limit max_calls must be a positive integer")
        if isinstance(self.period_seconds, bool) or not isinstance(self.period_seconds, (int, float)):
            raise ConfigurationError("Rate limit period_seconds must be a positive number")
        if not math.isfinite(self.period_seconds) or self.period_seconds <= 0:
            raise ConfigurationError("Rate limit period_seconds must be a positive finite number")


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int = 3
    backoff_seconds: float = 0.5
    max_backoff_seconds: float = 8.0
    retry_statuses: tuple[int, ...] = (408, 425, 429, 500, 502, 503, 504)

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ConfigurationError("Retry max_attempts must be a positive integer")
        for name in ("backoff_seconds", "max_backoff_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ConfigurationError(f"Retry {name} must be a non-negative finite number")
        if self.max_backoff_seconds < self.backoff_seconds:
            raise ConfigurationError("Retry max_backoff_seconds must be at least backoff_seconds")
        if not self.retry_statuses or any(isinstance(code, bool) or not isinstance(code, int) for code in self.retry_statuses):
            raise ConfigurationError("Retry statuses must be a non-empty sequence of HTTP status integers")



class RateLimiter:
    """Thread-safe sliding-window limiter with a deterministic retry delay."""

    def __init__(self, config: RateLimitConfig, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config
        self._clock = clock
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def check(self) -> tuple[bool, float]:
        now = self._clock()
        with self._lock:
            cutoff = now - self.config.period_seconds
            while self._calls and self._calls[0] <= cutoff:
                self._calls.popleft()
            if len(self._calls) < self.config.max_calls:
                self._calls.append(now)
                return True, 0.0
            return False, max(0.0, self._calls[0] + self.config.period_seconds - now)

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()


@runtime_checkable
class ExternalDestination(Protocol):
    name: str

    def send(self, message: Any) -> DeliveryResult: ...


@runtime_checkable
class WebSocketDestination(Protocol):
    """Minimal interface for user-supplied synchronous WebSocket destinations."""

    def connect(self) -> Any: ...

    def send_json(self, payload: Mapping[str, Any]) -> Any: ...

    def receive_json(self, *, timeout: float | None = None) -> Any: ...

    def close(self) -> None: ...


class BotAdapter(ABC):
    """Generic adapter contract with environment auth, retry, limits, and safe status.

    Operational delivery failures are returned as :class:`DeliveryResult`; invalid
    configuration and unsafe payloads raise explicit exceptions. ``connect()`` is
    required before ``send()`` so construction never causes external traffic.
    """

    kind = "bot"
    supports_receive = False
    is_mock = False

    def __init__(
        self,
        name: str,
        *,
        enabled: bool = True,
        allow_sensitive_data: bool = False,
        rate_limit: RateLimitConfig | None = None,
        retry: RetryConfig | None = None,
        history_size: int = 100,
        max_payload_bytes: int = 64 * 1024,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise AdapterConfigurationError("Adapter name must be a non-empty string")
        if not isinstance(enabled, bool) or not isinstance(allow_sensitive_data, bool):
            raise AdapterConfigurationError("enabled and allow_sensitive_data must be boolean")
        if isinstance(history_size, bool) or not isinstance(history_size, int) or history_size < 1:
            raise AdapterConfigurationError("history_size must be a positive integer")
        selected_rate_limit = rate_limit or RateLimitConfig()
        selected_retry = retry or RetryConfig()
        if isinstance(selected_rate_limit, Mapping):
            selected_rate_limit = RateLimitConfig(**dict(selected_rate_limit))
        if isinstance(selected_retry, Mapping):
            selected_retry = RetryConfig(**dict(selected_retry))
        if not isinstance(selected_rate_limit, RateLimitConfig) or not isinstance(selected_retry, RetryConfig):
            raise AdapterConfigurationError("rate_limit and retry must be configuration mappings or config instances")
        self.name = name.strip()
        self.enabled = enabled
        self.allow_sensitive_data = allow_sensitive_data
        self.rate_limit = selected_rate_limit
        self.retry = selected_retry
        self.history_size = history_size
        self._guard = PayloadGuard(max_bytes=max_payload_bytes)
        self._limiter = RateLimiter(self.rate_limit, clock=clock)
        self._clock = clock
        self._sleep = sleep
        self._connected = False
        self._state_lock = threading.RLock()
        self._history_lock = threading.Lock()
        self._secrets: tuple[str, ...] = ()
        self._credential_env_names: tuple[str, ...] = ()
        self._errors: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._last_error: str | None = None
        self._sent_count = 0
        self._failed_count = 0
        self._rate_limited_count = 0

    @property
    def connected(self) -> bool:
        with self._state_lock:
            return self._connected

    @property
    def last_error(self) -> str | None:
        with self._history_lock:
            return self._last_error

    @property
    def secrets_configured(self) -> bool:
        return bool(self._secrets)

    def connect(self) -> "BotAdapter":
        if not self.enabled:
            raise AdapterConfigurationError(f"Adapter {self.name!r} is disabled; enable it explicitly before connecting")
        with self._state_lock:
            if self._connected:
                return self
            try:
                self._connect()
            except Exception as exc:
                self._record_error(exc)
                raise
            self._connected = True
        return self

    def disconnect(self) -> None:
        with self._state_lock:
            if not self._connected:
                return
            try:
                self._disconnect()
            except Exception as exc:
                self._record_error(exc)
                raise
            finally:
                self._connected = False

    def close(self) -> None:
        self.disconnect()

    def __enter__(self) -> "BotAdapter":
        return self.connect()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.disconnect()

    @abstractmethod
    def _connect(self) -> None: ...

    @abstractmethod
    def _disconnect(self) -> None: ...

    def receive(self, *, timeout: float | None = None) -> Any:
        raise NotImplementedError(f"Adapter {self.name!r} does not support receiving messages")

    def send(
        self,
        message: BotMessage | str | Mapping[str, Any],
        *,
        allow_sensitive_data: bool | None = None,
    ) -> DeliveryResult:
        if not self.enabled:
            raise AdapterConfigurationError(f"Adapter {self.name!r} is disabled")
        if not self.connected:
            raise AdapterConfigurationError(f"Adapter {self.name!r} must be connected before sending")
        if allow_sensitive_data is not None and not isinstance(allow_sensitive_data, bool):
            raise AdapterConfigurationError("allow_sensitive_data must be boolean or None")
        try:
            prepared_message, prepared_event = self._prepare(message, allow_sensitive_data=allow_sensitive_data)
        except (DataValidationError, SensitiveDataError) as exc:
            self._record_error(exc)
            raise

        allowed, retry_after = self._limiter.check()
        if not allowed:
            error = RateLimitError("Local adapter rate limit exceeded", retry_after=retry_after)
            self._record_error(error)
            with self._history_lock:
                self._rate_limited_count += 1
            return DeliveryResult(
                destination=self.name, success=False, status="rate_limited", error=str(error),
                retry_after=retry_after, event_id=prepared_event.event_id if prepared_event else prepared_message.event_id,
                event_type=prepared_event.event_type if prepared_event else None,
            )

        result = self._execute_with_retry(prepared_message, prepared_event)
        with self._history_lock:
            if result.success:
                self._sent_count += 1
            else:
                self._failed_count += 1
        return result

    def status(self) -> dict[str, Any]:
        details = self._status_details()
        with self._history_lock:
            last_error = self._last_error
            errors = [dict(item) for item in self._errors]
            sent, failed, limited = self._sent_count, self._failed_count, self._rate_limited_count
        value = {
            "name": self.name, "kind": self.kind, "enabled": self.enabled,
            "connected": self.connected, "mock": self.is_mock,
            "supports_receive": self.supports_receive,
            "allow_sensitive_data": self.allow_sensitive_data,
            "credentials_configured": self.secrets_configured,
            "credential_env_vars": list(self._credential_env_names),
            "sent_count": sent, "failed_count": failed, "rate_limited_count": limited,
            "last_error": last_error, "errors": errors, **details,
        }
        return redact_secrets(value, self._secrets)

    def health(self) -> dict[str, Any]:
        status = self.status()
        healthy = status["enabled"] and status["connected"] and status["last_error"] is None
        return {"name": self.name, "healthy": healthy, "connected": status["connected"], "last_error": status["last_error"]}

    def _status_details(self) -> dict[str, Any]:
        return {}

    def _set_credentials(self, values: Sequence[str], *, env_names: Sequence[str] = ()) -> None:
        self._secrets = tuple(str(value) for value in values if value)
        self._credential_env_names = tuple(str(name) for name in env_names if name)

    def _record_error(self, error: BaseException | str) -> None:
        message = safe_error(error, self._secrets)
        with self._history_lock:
            self._last_error = message
            self._errors.append({
                "timestamp": datetime.now().astimezone().isoformat(),
                "type": type(error).__name__ if isinstance(error, BaseException) else "Error",
                "error": message,
            })

    def _prepare(
        self,
        message: BotMessage | str | Mapping[str, Any],
        *,
        allow_sensitive_data: bool | None,
    ) -> tuple[BotMessage, Any | None]:
        from .events import IntegrationEvent, coerce_event

        event: IntegrationEvent | None = None
        if isinstance(message, BotMessage):
            selected = message
        elif isinstance(message, str):
            selected = BotMessage(text=message)
        elif isinstance(message, IntegrationEvent):
            event = message
            selected = BotMessage(text=event.render_text(), event_id=event.event_id)
        elif isinstance(message, Mapping):
            if "text" in message:
                selected = BotMessage(
                    text=message["text"], recipient=message.get("recipient"),
                    metadata=message.get("metadata", {}), event_id=message.get("event_id"),
                )
            else:
                event = coerce_event(message)
                selected = BotMessage(text=event.render_text(), event_id=event.event_id)
        else:
            raise DataValidationError("Message must be BotMessage, text, a message mapping, or an event")
        wire: dict[str, Any] = {"message": selected.to_dict()}
        if event is not None:
            wire["event"] = event.to_dict()
        sensitive = self.allow_sensitive_data if allow_sensitive_data is None else self.allow_sensitive_data and allow_sensitive_data
        prepared = self._guard.prepare(wire, allow_sensitive_data=sensitive, secrets=self._secrets)
        clean_message = BotMessage(
            text=prepared["message"]["text"], recipient=prepared["message"]["recipient"],
            metadata=prepared["message"]["metadata"], event_id=prepared["message"]["event_id"],
        )
        clean_event = IntegrationEvent.from_mapping(prepared["event"]) if event is not None else None
        return clean_message, clean_event

    def _execute_with_retry(self, message: BotMessage, event: Any | None) -> DeliveryResult:
        last_error: DeliveryError | None = None
        attempts_made = 0
        for attempt in range(1, self.retry.max_attempts + 1):
            attempts_made = attempt
            if attempt > 1:
                allowed, retry_after = self._limiter.check()
                if not allowed:
                    last_error = RateLimitError("Local adapter rate limit exceeded during retry", retry_after=retry_after)
                    break
            try:
                result = self._send_prepared(message, event, attempt)
                if not isinstance(result, DeliveryResult):
                    raise DeliveryError("Adapter _send_prepared() must return DeliveryResult")
                return replace(
                    result, destination=self.name, attempts=attempt,
                    event_id=result.event_id or (event.event_id if event is not None else message.event_id),
                    event_type=result.event_type or (event.event_type if event is not None else None),
                )
            except DeliveryError as exc:
                last_error = exc
                if not exc.retryable or attempt >= self.retry.max_attempts:
                    break
                delay = exc.retry_after
                if delay is None:
                    delay = min(self.retry.backoff_seconds * (2 ** (attempt - 1)), self.retry.max_backoff_seconds)
                if delay > 0:
                    self._sleep(delay)
            except Exception as exc:
                last_error = DeliveryError(safe_error(exc, self._secrets))
                self._record_error(exc)
                break
        error = last_error or DeliveryError("Delivery failed")
        self._record_error(error)
        return DeliveryResult(
            destination=self.name, success=False,
            status="rate_limited" if isinstance(error, RateLimitError) else "failed",
            error=safe_error(error, self._secrets), attempts=attempts_made,
            status_code=error.status_code, retry_after=error.retry_after,
            event_id=event.event_id if event is not None else message.event_id,
            event_type=event.event_type if event is not None else None,
        )

    @abstractmethod
    def _send_prepared(self, message: BotMessage, event: Any | None, attempt: int) -> DeliveryResult: ...


__all__ = [
    "BotAdapter", "BotMessage", "DeliveryResult", "ExternalDestination", "RateLimitConfig",
    "RateLimiter", "RetryConfig", "WebSocketDestination",
]
