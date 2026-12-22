from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
import math
import threading
import time
from typing import Any
from uuid import uuid4

from .contracts import BotAdapter, DeliveryResult
from .errors import AdapterConfigurationError
from .events import EventBus, IntegrationEvent, TopicFilter, coerce_event
from .security import PayloadGuard, reject_plaintext_credentials, safe_error


@dataclass(frozen=True)
class NotificationRule:
    topics: tuple[str, ...]
    destination: str
    route_id: str = ""
    enabled: bool = True
    throttle_seconds: float = 0.0
    duplicate_window_seconds: float = 300.0
    allow_sensitive_data: bool = False

    def __post_init__(self) -> None:
        topics = (self.topics,) if isinstance(self.topics, str) else tuple(self.topics)
        if not topics or any(not isinstance(topic, str) or not topic.strip() for topic in topics):
            raise AdapterConfigurationError("Notification topics must contain non-empty strings")
        if not isinstance(self.destination, str) or not self.destination.strip():
            raise AdapterConfigurationError("Notification destination must be a non-empty name")
        if not self.route_id:
            object.__setattr__(self, "route_id", str(uuid4()))
        if not isinstance(self.route_id, str):
            raise AdapterConfigurationError("Notification route_id must be a string")
        for name in ("enabled", "allow_sensitive_data"):
            if not isinstance(getattr(self, name), bool):
                raise AdapterConfigurationError(f"Notification {name} must be boolean")
        for name in ("throttle_seconds", "duplicate_window_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise AdapterConfigurationError(f"Notification {name} must be a non-negative finite number")
        object.__setattr__(self, "topics", tuple(topic.strip() for topic in topics))
        object.__setattr__(self, "destination", self.destination.strip())


class NotificationManager:
    """Configurable event notifications with throttling, deduplication, and history."""

    def __init__(
        self,
        bus: EventBus | None = None,
        destinations: Mapping[str, BotAdapter | Callable[[IntegrationEvent], Any]] | None = None,
        *,
        enabled: bool = True,
        history_size: int = 500,
        default_throttle_seconds: float = 0.0,
        default_duplicate_window_seconds: float = 300.0,
        dedup_cache_size: int = 1_000,
        payload_guard: PayloadGuard | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(enabled, bool):
            raise AdapterConfigurationError("Notification enabled must be boolean")
        if isinstance(history_size, bool) or not isinstance(history_size, int) or history_size < 1:
            raise AdapterConfigurationError("Notification history_size must be a positive integer")
        if isinstance(dedup_cache_size, bool) or not isinstance(dedup_cache_size, int) or dedup_cache_size < 1:
            raise AdapterConfigurationError("Notification dedup_cache_size must be a positive integer")
        if not callable(clock):
            raise AdapterConfigurationError("Notification clock must be callable")
        for name, value in (
            ("default_throttle_seconds", default_throttle_seconds),
            ("default_duplicate_window_seconds", default_duplicate_window_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise AdapterConfigurationError(f"Notification {name} must be a non-negative finite number")
        self.enabled = enabled
        self.history_size = history_size
        self.default_throttle_seconds = float(default_throttle_seconds)
        self.default_duplicate_window_seconds = float(default_duplicate_window_seconds)
        self.dedup_cache_size = dedup_cache_size
        self.bus = bus or EventBus(payload_guard=payload_guard)
        self._destinations: dict[str, BotAdapter | Callable[[IntegrationEvent], Any]] = {}
        self._rules: OrderedDict[str, NotificationRule] = OrderedDict()
        self._history: deque[DeliveryResult] = deque(maxlen=history_size)
        self._last_attempt: dict[tuple[str, str], float] = {}
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._clock = clock
        self._lock = threading.RLock()
        for name, destination in (destinations or {}).items():
            self.register_destination(name, destination)

    def register_destination(self, name: str, destination: BotAdapter | Callable[[IntegrationEvent], Any]) -> None:
        if not isinstance(name, str) or not name.strip():
            raise AdapterConfigurationError("Destination name must be a non-empty string")
        if not callable(destination) and not callable(getattr(destination, "send", None)):
            raise AdapterConfigurationError("Destination must be callable or expose send()")
        self._destinations[name.strip()] = destination

    def add_rule(
        self,
        topics: str | Iterable[str],
        destination: str,
        *,
        enabled: bool = True,
        throttle_seconds: float | None = None,
        duplicate_window_seconds: float | None = None,
        allow_sensitive_data: bool = False,
        route_id: str | None = None,
    ) -> str:
        rule = NotificationRule(
            topics=topics, destination=destination, route_id=route_id or "",
            enabled=enabled,
            throttle_seconds=self.default_throttle_seconds if throttle_seconds is None else throttle_seconds,
            duplicate_window_seconds=(
                self.default_duplicate_window_seconds if duplicate_window_seconds is None else duplicate_window_seconds
            ),
            allow_sensitive_data=allow_sensitive_data,
        )
        return self._install(rule)

    def _install(self, rule: NotificationRule) -> str:
        if rule.route_id in self._rules:
            raise AdapterConfigurationError(f"Notification route {rule.route_id!r} is already registered")
        self._rules[rule.route_id] = rule

        def dispatch(event: IntegrationEvent, selected_id: str = rule.route_id) -> DeliveryResult:
            return self._dispatch(selected_id, event)

        self.bus.subscribe(
            rule.topics, dispatch, name=rule.destination, route_id=rule.route_id,
            allow_sensitive_data=rule.allow_sensitive_data,
        )
        return rule.route_id

    def configure(self, configuration: Mapping[str, Any], *, replace: bool = False) -> list[str]:
        """Install rules from ``{topic: destination | options | [options, ...]}``."""
        if not isinstance(configuration, Mapping):
            raise AdapterConfigurationError("Notification configuration must be a mapping")
        reject_plaintext_credentials(configuration, path="notifications")
        if replace:
            self.clear_rules()
        route_ids: list[str] = []
        for topic, raw in configuration.items():
            if isinstance(raw, (str, Mapping)):
                entries = [raw]
            elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
                entries = list(raw)
            else:
                raise AdapterConfigurationError(f"Notification configuration for {topic!r} must be a mapping, name, or list")
            for entry in entries:
                if isinstance(entry, str):
                    options: Mapping[str, Any] = {"destination": entry}
                elif isinstance(entry, Mapping):
                    options = entry
                else:
                    raise AdapterConfigurationError(f"Notification rule for {topic!r} must be a mapping or destination name")
                destination = options.get("destination")
                destinations = options.get("destinations")
                if destination is None and isinstance(destinations, (list, tuple)):
                    if not destinations or any(not isinstance(item, str) or not item.strip() for item in destinations):
                        raise AdapterConfigurationError(f"Notification destinations for {topic!r} must be non-empty names")
                    for selected in destinations:
                        selected_options = dict(options)
                        selected_options["destination"] = selected
                        route_ids.append(self._add_configured_rule(topic, selected_options))
                    continue
                if not isinstance(destination, str) or not destination.strip():
                    raise AdapterConfigurationError(f"Notification rule for {topic!r} requires destination")
                route_ids.append(self._add_configured_rule(topic, options))
        return route_ids

    def _add_configured_rule(self, topic: str, options: Mapping[str, Any]) -> str:
        destination = options.get("destination")
        if not isinstance(destination, str) or not destination.strip():
            raise AdapterConfigurationError(f"Notification rule for {topic!r} requires destination")
        return self.add_rule(
            (topic,), destination,
            enabled=options.get("enabled", True),
            throttle_seconds=options.get("throttle_seconds"),
            duplicate_window_seconds=options.get("duplicate_window_seconds"),
            allow_sensitive_data=options.get("allow_sensitive_data", False),
            route_id=options.get("route_id"),
        )

    def clear_rules(self) -> None:
        with self._lock:
            for route_id in list(self._rules):
                self.bus.unsubscribe(route_id)
                self._rules.pop(route_id, None)
            self._last_attempt.clear()
            self._seen.clear()

    def remove_rule(self, route_id: str) -> None:
        with self._lock:
            self.bus.unsubscribe(route_id)
            self._rules.pop(route_id, None)

    def rules(self) -> list[NotificationRule]:
        with self._lock:
            return list(self._rules.values())

    def set_enabled(self, topic_or_route_id: str, enabled: bool) -> int:
        if not isinstance(enabled, bool):
            raise AdapterConfigurationError("enabled must be boolean")
        matcher = TopicFilter((topic_or_route_id,))
        changed = 0
        with self._lock:
            for route_id, rule in list(self._rules.items()):
                if route_id == topic_or_route_id or any(matcher.matches(topic) for topic in rule.topics):
                    self._rules[route_id] = replace(rule, enabled=enabled)
                    changed += 1
        return changed

    def _cleanup_seen(self, now: float) -> None:
        expired = [key for key, expires in self._seen.items() if expires <= now]
        for key in expired:
            self._seen.pop(key, None)
        while len(self._seen) > self.dedup_cache_size:
            self._seen.popitem(last=False)

    def _dispatch(self, route_id: str, event: IntegrationEvent) -> DeliveryResult:
        with self._lock:
            rule = self._rules.get(route_id)
        if rule is None:
            return DeliveryResult(destination=route_id, status="skipped", error="Notification rule no longer exists")
        if not rule.enabled:
            result = DeliveryResult(
                destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                success=False, status="disabled", error="Notification is disabled for this event",
            )
            self._record(result)
            return result
        now = self._clock()
        new_keys: list[str] = []
        with self._lock:
            self._cleanup_seen(now)
            if rule.duplicate_window_seconds > 0:
                duplicate_keys = (
                    f"{route_id}:id:{event.event_id}",
                    f"{route_id}:fingerprint:{event.fingerprint()}",
                )
                for key in duplicate_keys:
                    expiry = self._seen.get(key)
                    if expiry is not None and expiry > now:
                        result = DeliveryResult(
                            destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                            success=False, status="duplicate", error="Duplicate event suppressed",
                        )
                        self._record(result)
                        return result
                for key in duplicate_keys:
                    self._seen[key] = now + rule.duplicate_window_seconds
                    self._seen.move_to_end(key)
                    new_keys.append(key)
                self._cleanup_seen(now)
            throttle_key = (route_id, event.event_type)
            last_attempt = self._last_attempt.get(throttle_key)
            if rule.throttle_seconds > 0 and last_attempt is not None and now - last_attempt < rule.throttle_seconds:
                for key in new_keys:
                    self._seen.pop(key, None)
                result = DeliveryResult(
                    destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                    success=False, status="throttled", error="Notification throttled for this event type",
                    retry_after=max(0.0, rule.throttle_seconds - (now - last_attempt)),
                )
                self._record(result)
                return result
            self._last_attempt[throttle_key] = now
            destination = self._destinations.get(rule.destination)
        try:
            if destination is None:
                raise AdapterConfigurationError(f"Notification destination {rule.destination!r} is not registered")
            outcome = destination(event) if callable(destination) else destination.send(event)
            if isinstance(outcome, DeliveryResult):
                result = replace(
                    outcome, destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                )
            elif isinstance(outcome, Mapping):
                values = dict(outcome)
                allowed = set(DeliveryResult.__dataclass_fields__) - {"destination", "event_id", "event_type"}
                result = DeliveryResult(
                    destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                    **{key: value for key, value in values.items() if key in allowed},
                )
            elif outcome is False:
                result = DeliveryResult(
                    destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                    success=False, status="failed", error="Destination returned False",
                )
            else:
                result = DeliveryResult(
                    destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                    success=True, status="sent",
                )
        except Exception as exc:
            result = DeliveryResult(
                destination=rule.destination, event_id=event.event_id, event_type=event.event_type,
                success=False, status="failed", error=safe_error(exc), attempts=1,
            )
        if not result.success:
            with self._lock:
                for key in new_keys:
                    self._seen.pop(key, None)
        self._record(result)
        return result

    def _record(self, result: DeliveryResult) -> None:
        with self._lock:
            self._history.append(result)

    def notify(self, event: IntegrationEvent | Mapping[str, Any]) -> list[DeliveryResult]:
        selected = coerce_event(event)
        if not self.enabled:
            result = DeliveryResult(
                destination="notifications", event_id=selected.event_id, event_type=selected.event_type,
                success=False, status="disabled", error="Notification manager is disabled",
            )
            self._record(result)
            return [result]
        results = self.bus.publish(selected)
        # Payload-guard rejections occur before a route callback is invoked.
        for result in results:
            if result.status == "rejected":
                self._record(result)
        return results

    def history(
        self,
        *,
        limit: int | None = None,
        event_type: str | None = None,
        destination: str | None = None,
        status: str | None = None,
    ) -> list[DeliveryResult]:
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise AdapterConfigurationError("History limit must be a non-negative integer or None")
        with self._lock:
            values = list(self._history)
        values.reverse()
        values = [
            item for item in values
            if (event_type is None or item.event_type == event_type)
            and (destination is None or item.destination == destination)
            and (status is None or item.status == status)
        ]
        return values if limit is None else values[:limit]

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def delivery_status(self) -> dict[str, Any]:
        with self._lock:
            history = list(self._history)
            counts: dict[str, int] = {}
            destinations: dict[str, int] = {}
            for item in history:
                counts[item.status] = counts.get(item.status, 0) + 1
                destinations[item.destination] = destinations.get(item.destination, 0) + 1
            return {
                "enabled": self.enabled, "history_size": self.history_size,
                "history_count": len(history), "sent": counts.get("sent", 0) + counts.get("mock_sent", 0),
                "failed": counts.get("failed", 0) + counts.get("rejected", 0),
                "duplicate": counts.get("duplicate", 0), "throttled": counts.get("throttled", 0),
                "disabled": counts.get("disabled", 0), "status_counts": counts,
                "destinations": destinations, "dedup_entries": len(self._seen),
            }

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "destinations": sorted(self._destinations),
            "rules": [
                {
                    "route_id": rule.route_id, "topics": list(rule.topics),
                    "destination": rule.destination, "enabled": rule.enabled,
                    "throttle_seconds": rule.throttle_seconds,
                    "duplicate_window_seconds": rule.duplicate_window_seconds,
                    "allow_sensitive_data": rule.allow_sensitive_data,
                }
                for rule in self.rules()
            ],
            **self.delivery_status(),
        }


__all__ = ["NotificationManager", "NotificationRule"]
