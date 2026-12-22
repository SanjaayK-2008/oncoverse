from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import hashlib
import hmac
import json
import math
import threading
import time
from typing import Any

from .errors import AdapterConfigurationError, AuthenticationError, SensitiveDataError, WebhookValidationError
from .events import IntegrationEvent, TopicFilter, coerce_event
from .security import PayloadGuard, read_env_credential


def compute_webhook_signature(secret: str, body: bytes, *, timestamp: str | None = None) -> str:
    """Return ``sha256=<hex>`` over an optional timestamp and the exact body bytes."""
    if not isinstance(secret, str) or not secret:
        raise AuthenticationError("Webhook signing secret must be non-empty")
    if not isinstance(body, bytes):
        raise WebhookValidationError("Webhook body must be bytes")
    signed = body if timestamp is None else f"{timestamp}.".encode("ascii") + body
    return f"sha256={hmac.new(secret.encode('utf-8'), signed, hashlib.sha256).hexdigest()}"


class WebhookReceiver:
    """Authenticate, parse, and validate incoming OncoVerse webhook events.

    This receiver performs no network I/O. An API route can pass the raw request
    body and headers to :meth:`handle`. Signatures are constant-time checked and
    event IDs/body digests are cached for replay prevention.
    """

    def __init__(
        self,
        *,
        secret_env: str | None = None,
        signature_header: str = "X-OncoVerse-Signature-256",
        timestamp_header: str | None = "X-OncoVerse-Timestamp",
        event_type_header: str = "X-OncoVerse-Event",
        max_timestamp_skew_seconds: float = 300.0,
        max_body_bytes: int = 1024 * 1024,
        allowed_topics: str | Sequence[str] | None = None,
        replay_cache_size: int = 1_000,
        allow_sensitive_data: bool = False,
        clock: float | None = None,
    ) -> None:
        if secret_env is None:
            raise AdapterConfigurationError("WebhookReceiver requires an explicit secret_env environment-variable name")
        if not signature_header or not event_type_header:
            raise AdapterConfigurationError("Webhook header names must be non-empty")
        if isinstance(max_timestamp_skew_seconds, bool) or not isinstance(max_timestamp_skew_seconds, (int, float)):
            raise AdapterConfigurationError("max_timestamp_skew_seconds must be a non-negative number")
        if not math.isfinite(max_timestamp_skew_seconds) or max_timestamp_skew_seconds < 0:
            raise AdapterConfigurationError("max_timestamp_skew_seconds must be a non-negative finite number")
        for name, value in (("max_body_bytes", max_body_bytes), ("replay_cache_size", replay_cache_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise AdapterConfigurationError(f"{name} must be a positive integer")
        if not isinstance(allow_sensitive_data, bool):
            raise AdapterConfigurationError("allow_sensitive_data must be boolean")
        self.secret_env = secret_env
        self.signature_header = signature_header
        self.timestamp_header = timestamp_header
        self.event_type_header = event_type_header
        self.max_timestamp_skew_seconds = float(max_timestamp_skew_seconds)
        self.max_body_bytes = max_body_bytes
        self.topic_filter = TopicFilter(allowed_topics) if allowed_topics is not None else None
        self.replay_cache_size = replay_cache_size
        self.allow_sensitive_data = allow_sensitive_data
        self._clock = clock
        self._guard = PayloadGuard(max_bytes=max_body_bytes)
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    def _now(self) -> float:
        return time.monotonic() if self._clock is None else float(self._clock)

    def _headers(self, headers: Mapping[str, Any]) -> dict[str, str]:
        if not isinstance(headers, Mapping):
            raise WebhookValidationError("Webhook headers must be a mapping")
        return {str(key).lower(): str(value) for key, value in headers.items()}

    def verify(self, headers: Mapping[str, Any], body: bytes) -> None:
        if not isinstance(body, bytes):
            raise WebhookValidationError("Webhook body must be bytes")
        if len(body) > self.max_body_bytes:
            raise WebhookValidationError(f"Webhook body exceeds {self.max_body_bytes} bytes")
        normalized = self._headers(headers)
        provided = normalized.get(self.signature_header.lower())
        timestamp = normalized.get(self.timestamp_header.lower()) if self.timestamp_header else None
        if not provided:
            raise WebhookValidationError("Webhook signature header is missing")
        if timestamp is not None:
            try:
                value = float(timestamp)
            except ValueError as exc:
                raise WebhookValidationError("Webhook timestamp is invalid") from exc
            if not math.isfinite(value) or abs(time.time() - value) > self.max_timestamp_skew_seconds:
                raise WebhookValidationError("Webhook timestamp is outside the allowed clock-skew window")
        credential = read_env_credential(self.secret_env, required=True)
        assert credential is not None
        expected = compute_webhook_signature(credential, body, timestamp=timestamp)
        if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("ascii")):
            raise WebhookValidationError("Webhook signature verification failed")

    def _check_replays(self, keys: tuple[str, ...]) -> None:
        now = self._now()
        with self._lock:
            if any(key in self._seen for key in keys):
                raise WebhookValidationError("Webhook delivery was already processed")
            for key in keys:
                self._seen[key] = now
                self._seen.move_to_end(key)
            while len(self._seen) > self.replay_cache_size:
                self._seen.popitem(last=False)

    def handle(
        self,
        headers: Mapping[str, Any],
        body: bytes,
        *,
        allow_sensitive_data: bool | None = None,
    ) -> IntegrationEvent:
        if allow_sensitive_data is not None and not isinstance(allow_sensitive_data, bool):
            raise WebhookValidationError("allow_sensitive_data must be boolean or None")
        self.verify(headers, body)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebhookValidationError("Webhook body must be valid UTF-8 JSON") from exc
        if not isinstance(payload, Mapping):
            raise WebhookValidationError("Webhook JSON root must be an object")
        normalized = self._headers(headers)
        event_type = normalized.get(self.event_type_header.lower())
        try:
            event = coerce_event(IntegrationEvent.from_mapping(payload, event_type=event_type, source="webhook"))
        except AdapterConfigurationError as exc:
            raise WebhookValidationError(str(exc)) from exc
        if self.topic_filter is not None and not self.topic_filter.matches(event.event_type):
            raise WebhookValidationError(f"Webhook topic {event.event_type!r} is not allowed")
        sensitive = self.allow_sensitive_data if allow_sensitive_data is None else self.allow_sensitive_data and bool(allow_sensitive_data)
        try:
            clean = self._guard.prepare(event.to_dict(), allow_sensitive_data=sensitive)
        except SensitiveDataError as exc:
            raise WebhookValidationError(str(exc)) from exc
        validated = IntegrationEvent.from_mapping(clean)
        digest = hashlib.sha256(body).hexdigest()
        self._check_replays((f"id:{validated.event_id}", f"body:{digest}"))
        return validated

    def status(self) -> dict[str, Any]:
        with self._lock:
            replay_entries = len(self._seen)
        return {
            "kind": "webhook_receiver", "configured": True,
            "secret_env": self.secret_env, "signature_header": self.signature_header,
            "timestamp_header": self.timestamp_header, "event_type_header": self.event_type_header,
            "allowed_topics": list(self.topic_filter.patterns) if self.topic_filter else None,
            "max_body_bytes": self.max_body_bytes, "replay_entries": replay_entries,
            "allow_sensitive_data": self.allow_sensitive_data,
        }


__all__ = ["WebhookReceiver", "compute_webhook_signature"]
