from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from fnmatch import fnmatchcase
import hashlib
import json
import re
import threading
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from .errors import AdapterConfigurationError, SensitiveDataError
from .security import PayloadGuard, redact_text, safe_error

if TYPE_CHECKING:
    from .contracts import BotAdapter, DeliveryResult


EVENT_TYPES = frozenset({
    "prediction.completed", "prediction.failed",
    "dataset.processing", "dataset.processing.started", "dataset.processing.completed", "dataset.processing.failed",
    "training.started", "training.completed", "training.failed",
    "experiment.started", "experiment.completed", "experiment.failed",
    "stream.status", "stream.connected", "stream.disconnected", "stream.error",
    "hardware.connection", "hardware.connected", "hardware.disconnected", "hardware.error",
    "system.error",
})
_EVENT_NAME = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_*?-]+)+$")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class IntegrationEvent:
    """Serializable, secret-safe event envelope used by all destinations."""

    event_type: str = "integration.event"
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=utc_now)
    source: str = "oncoverse"
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, str) or not _EVENT_NAME.fullmatch(self.event_type):
            raise AdapterConfigurationError("event_type must be a lower-case dotted topic name")
        if not isinstance(self.event_id, str) or not self.event_id.strip() or len(self.event_id) > 200:
            raise AdapterConfigurationError("event_id must be a non-empty string of at most 200 characters")
        if not isinstance(self.timestamp, datetime):
            raise AdapterConfigurationError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None:
            object.__setattr__(self, "timestamp", self.timestamp.replace(tzinfo=timezone.utc))
        if not isinstance(self.source, str) or not self.source.strip():
            raise AdapterConfigurationError("source must be a non-empty string")
        if not isinstance(self.payload, Mapping):
            raise AdapterConfigurationError("payload must be a mapping")
        object.__setattr__(self, "payload", dict(self.payload))

    @property
    def topic(self) -> str:
        return self.event_type

    @property
    def data(self) -> Mapping[str, Any]:
        return self.payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        event_type: str | None = None,
        source: str = "oncoverse",
    ) -> "IntegrationEvent":
        if not isinstance(value, Mapping):
            raise AdapterConfigurationError("Event data must be a mapping")
        selected_type = event_type or value.get("event_type") or value.get("type") or "integration.event"
        selected_id = value.get("event_id") or value.get("id") or str(uuid4())
        timestamp = value.get("timestamp") or utc_now()
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError as exc:
                raise AdapterConfigurationError("Event timestamp must be ISO-8601") from exc
        payload = value.get("payload")
        if payload is None:
            payload = value.get("data")
        if payload is None:
            payload = {key: item for key, item in value.items() if key not in {"event_type", "type", "event_id", "id", "timestamp", "source"}}
        return cls(
            event_type=str(selected_type), event_id=str(selected_id), timestamp=timestamp,
            source=str(value.get("source") or source), payload=payload,
        )

    def fingerprint(self) -> str:
        """Stable content fingerprint, excluding delivery-specific ID and timestamp."""
        content = {"event_type": self.event_type, "source": self.source, "payload": self.payload}
        encoded = json.dumps(content, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def render_text(self) -> str:
        summary = json.dumps(self.payload, ensure_ascii=False, sort_keys=True, default=str)
        return f"OncoVerse {self.event_type} ({self.event_id})\n{summary}"


@dataclass(frozen=True)
class PredictionEvent(IntegrationEvent):
    event_type: str = "prediction.completed"
    model: str | None = None
    task: str | None = None
    n_predictions: int | None = None
    status: str | None = None
    metrics: Mapping[str, Any] | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        payload = dict(self.payload)
        payload.update({key: value for key, value in {
            "model": self.model, "task": self.task, "n_predictions": self.n_predictions,
            "status": self.status, "metrics": self.metrics, "error": self.error,
        }.items() if value is not None})
        object.__setattr__(self, "payload", payload)


@dataclass(frozen=True)
class DatasetProcessingEvent(IntegrationEvent):
    event_type: str = "dataset.processing"
    dataset: str | None = None
    status: str | None = None
    n_samples: int | None = None
    n_features: int | None = None
    format: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        payload = dict(self.payload)
        payload.update({key: value for key, value in {
            "dataset": self.dataset, "status": self.status, "n_samples": self.n_samples,
            "n_features": self.n_features, "format": self.format, "error": self.error,
        }.items() if value is not None})
        object.__setattr__(self, "payload", payload)


@dataclass(frozen=True)
class TrainingEvent(IntegrationEvent):
    event_type: str = "training.completed"
    experiment_id: str | None = None
    status: str | None = None
    metrics: Mapping[str, Any] | None = None
    duration_seconds: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        payload = dict(self.payload)
        payload.update({key: value for key, value in {
            "experiment_id": self.experiment_id, "status": self.status, "metrics": self.metrics,
            "duration_seconds": self.duration_seconds, "error": self.error,
        }.items() if value is not None})
        object.__setattr__(self, "payload", payload)


@dataclass(frozen=True)
class ExperimentEvent(IntegrationEvent):
    event_type: str = "experiment.completed"
    experiment_id: str | None = None
    name: str | None = None
    status: str | None = None
    metrics: Mapping[str, Any] | None = None
    checkpoint: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        payload = dict(self.payload)
        payload.update({key: value for key, value in {
            "experiment_id": self.experiment_id, "name": self.name, "status": self.status,
            "metrics": self.metrics, "checkpoint": self.checkpoint, "error": self.error,
        }.items() if value is not None})
        object.__setattr__(self, "payload", payload)


@dataclass(frozen=True)
class StreamStatusEvent(IntegrationEvent):
    event_type: str = "stream.status"
    stream_id: str | None = None
    status: str | None = None
    sample_rate: float | None = None
    latency_ms: float | None = None
    dropped_samples: int | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        payload = dict(self.payload)
        payload.update({key: value for key, value in {
            "stream_id": self.stream_id, "status": self.status, "sample_rate": self.sample_rate,
            "latency_ms": self.latency_ms, "dropped_samples": self.dropped_samples, "error": self.error,
        }.items() if value is not None})
        object.__setattr__(self, "payload", payload)


@dataclass(frozen=True)
class HardwareConnectionEvent(IntegrationEvent):
    event_type: str = "hardware.connection"
    device_id: str | None = None
    status: str | None = None
    connected: bool | None = None
    details: Mapping[str, Any] | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        payload = dict(self.payload)
        payload.update({key: value for key, value in {
            "device_id": self.device_id, "status": self.status, "connected": self.connected,
            "details": self.details, "error": self.error,
        }.items() if value is not None})
        object.__setattr__(self, "payload", payload)


@dataclass(frozen=True)
class SystemErrorEvent(IntegrationEvent):
    event_type: str = "system.error"
    component: str | None = None
    error_type: str | None = None
    message: str | None = None
    severity: str = "error"

    def __post_init__(self) -> None:
        super().__post_init__()
        payload = dict(self.payload)
        payload.update({key: value for key, value in {
            "component": self.component, "error_type": self.error_type,
            "message": self.message, "severity": self.severity,
        }.items() if value is not None})
        object.__setattr__(self, "payload", payload)


def coerce_event(value: IntegrationEvent | Mapping[str, Any]) -> IntegrationEvent:
    if isinstance(value, IntegrationEvent):
        return value
    if isinstance(value, Mapping):
        return IntegrationEvent.from_mapping(value)
    raise AdapterConfigurationError("Expected an IntegrationEvent or event mapping")


@dataclass(frozen=True)
class TopicFilter:
    patterns: tuple[str, ...]

    def __post_init__(self) -> None:
        patterns = (self.patterns,) if isinstance(self.patterns, str) else tuple(self.patterns)
        if not patterns or any(not isinstance(pattern, str) or not pattern.strip() for pattern in patterns):
            raise AdapterConfigurationError("Topic filters require at least one non-empty pattern")
        object.__setattr__(self, "patterns", tuple(pattern.strip() for pattern in patterns))

    def matches(self, topic: str) -> bool:
        for pattern in self.patterns:
            if fnmatchcase(topic, pattern):
                return True
            if "*" not in pattern and "?" not in pattern and topic.startswith(f"{pattern}."):
                return True
        return False


@dataclass(frozen=True)
class EventRoute:
    route_id: str
    topics: TopicFilter
    destination: Any
    name: str | None = None
    enabled: bool = True
    allow_sensitive_data: bool = False
    predicate: Callable[[IntegrationEvent], bool] | None = None


class EventBus:
    """Synchronous, topic-filtered fan-out with isolated destination failures."""

    def __init__(
        self,
        *,
        resolver: Callable[[str], Any] | None = None,
        payload_guard: PayloadGuard | None = None,
    ) -> None:
        self._resolver = resolver
        self._guard = payload_guard or PayloadGuard()
        self._routes: dict[str, EventRoute] = {}
        self._lock = threading.RLock()

    @property
    def resolver(self) -> Callable[[str], Any] | None:
        return self._resolver

    def set_resolver(self, resolver: Callable[[str], Any] | None) -> None:
        self._resolver = resolver

    def subscribe(
        self,
        topics: str | Iterable[str],
        destination: Any,
        *,
        name: str | None = None,
        route_id: str | None = None,
        enabled: bool = True,
        allow_sensitive_data: bool = False,
        predicate: Callable[[IntegrationEvent], bool] | None = None,
    ) -> str:
        selected_id = route_id or str(uuid4())
        if predicate is not None and not callable(predicate):
            raise AdapterConfigurationError("Route predicate must be callable")
        with self._lock:
            if selected_id in self._routes:
                raise AdapterConfigurationError(f"Event route {selected_id!r} is already registered")
            route = EventRoute(
                selected_id, TopicFilter(topics), destination, name, bool(enabled),
                bool(allow_sensitive_data), predicate,
            )
            self._routes[selected_id] = route
        return selected_id

    def unsubscribe(self, route_id: str) -> None:
        with self._lock:
            self._routes.pop(route_id, None)

    def set_enabled(self, route_id: str, enabled: bool) -> None:
        with self._lock:
            route = self._routes[route_id]
            self._routes[route_id] = replace(route, enabled=bool(enabled))

    def routes(self) -> list[EventRoute]:
        with self._lock:
            return list(self._routes.values())

    def publish(self, event: IntegrationEvent | Mapping[str, Any]) -> list["DeliveryResult"]:
        from .contracts import DeliveryResult

        selected = coerce_event(event)
        results: list[DeliveryResult] = []
        with self._lock:
            routes = list(self._routes.values())
        for route in routes:
            destination_name = route.name or getattr(route.destination, "name", None) or route.route_id
            base = dict(destination=str(destination_name), event_id=selected.event_id, event_type=selected.event_type)
            if not route.enabled:
                results.append(DeliveryResult(**base, success=False, status="disabled", error="Notification route is disabled"))
                continue
            if not route.topics.matches(selected.event_type):
                continue
            try:
                if route.predicate is not None and not route.predicate(selected):
                    results.append(DeliveryResult(**base, success=False, status="skipped", error="Route predicate rejected the event"))
                    continue
                clean_payload = self._guard.prepare(
                    selected.to_dict(), allow_sensitive_data=route.allow_sensitive_data,
                )
                clean_event = IntegrationEvent.from_mapping(clean_payload)
                destination = route.destination
                if isinstance(destination, str):
                    if self._resolver is None:
                        raise AdapterConfigurationError(f"No resolver is configured for destination {destination!r}")
                    destination = self._resolver(destination)
                if not callable(destination) and not callable(getattr(destination, "send", None)):
                    raise AdapterConfigurationError("Event destination must be callable or expose send()")
                outcome = destination(clean_event) if callable(destination) else destination.send(clean_event)
                if isinstance(outcome, DeliveryResult):
                    results.append(replace(outcome, destination=str(destination_name), event_id=selected.event_id, event_type=selected.event_type))
                elif isinstance(outcome, Mapping):
                    values = dict(outcome)
                    allowed = set(DeliveryResult.__dataclass_fields__) - {"destination", "event_id", "event_type"}
                    results.append(DeliveryResult(**{**base, **{key: value for key, value in values.items() if key in allowed}}))
                elif outcome is False:
                    results.append(DeliveryResult(**base, success=False, status="failed", error="Destination returned False"))
                else:
                    results.append(DeliveryResult(**base, success=True, status="sent"))
            except Exception as exc:
                results.append(DeliveryResult(
                    **base, success=False, status="rejected" if isinstance(exc, SensitiveDataError) else "failed",
                    error=safe_error(exc), attempts=1,
                ))
        return results


__all__ = [
    "EVENT_TYPES", "DatasetProcessingEvent", "EventBus", "EventRoute", "ExperimentEvent",
    "HardwareConnectionEvent", "IntegrationEvent", "PredictionEvent", "StreamStatusEvent",
    "SystemErrorEvent", "TopicFilter", "TrainingEvent", "coerce_event", "utc_now",
]
