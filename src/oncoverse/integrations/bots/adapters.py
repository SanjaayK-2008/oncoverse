from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from email.utils import parsedate_to_datetime
import hashlib
import hmac
import importlib
import importlib.util
import json
import math
import re
from typing import Any
from uuid import uuid4

from ...core.exceptions import ConfigurationError, DependencyError
from .contracts import (
    BotAdapter, BotMessage, DeliveryResult, RateLimitConfig, RetryConfig,
)
from .errors import (
    AdapterConfigurationError, AuthenticationError, DeliveryError, RateLimitError,
)
from .security import (
    read_env_credential, redacted_endpoint, reject_plaintext_credentials,
    validate_endpoint,
)


_HEADER_NAME = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")


def _httpx_module():
    try:
        module = importlib.import_module("httpx")
    except ImportError as exc:
        raise DependencyError("httpx is required for HTTP webhook and bot delivery; install the project dependencies") from exc
    if not hasattr(module, "Client") or not hasattr(module, "Response"):
        raise DependencyError("The installed httpx module does not expose the required Client and Response APIs")
    return module


def _httpx_available() -> bool:
    try:
        return importlib.util.find_spec("httpx") is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _retry_after_value(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        try:
            target = parsedate_to_datetime(value)
            return max(0.0, target.timestamp() - __import__("time").time())
        except (TypeError, ValueError, OverflowError):
            return None


def _response_retry_after(response: Any) -> float | None:
    delay = _retry_after_value(response.headers.get("Retry-After"))
    if delay is not None:
        return delay
    try:
        body = response.json()
    except (ValueError, TypeError):
        return None
    if not isinstance(body, Mapping):
        return None
    value = body.get("retry_after")
    if value is None and isinstance(body.get("parameters"), Mapping):
        value = body["parameters"].get("retry_after")
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _validate_headers(headers: Mapping[str, str] | None, *, name: str) -> dict[str, str]:
    if headers is None:
        return {}
    if not isinstance(headers, Mapping):
        raise AdapterConfigurationError(f"{name} must be a mapping")
    reject_plaintext_credentials(headers, path=name)
    result: dict[str, str] = {}
    for key, value in headers.items():
        if not isinstance(key, str) or not _HEADER_NAME.fullmatch(key) or not isinstance(value, str):
            raise AdapterConfigurationError(f"{name} must contain valid HTTP header names and string values")
        result[key] = value
    return result


def _validate_credential_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    if headers is None:
        return {}
    if not isinstance(headers, Mapping):
        raise AdapterConfigurationError("credential_headers must map header names to environment-variable names")
    result: dict[str, str] = {}
    for key, value in headers.items():
        if not isinstance(key, str) or not _HEADER_NAME.fullmatch(key):
            raise AdapterConfigurationError("credential_headers contains an invalid HTTP header name")
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise AdapterConfigurationError("credential_headers values must be environment-variable names")
        result[key] = value
    return result


class HTTPOutputAdapter(BotAdapter):
    """Generic JSON output adapter backed by httpx.

    Endpoints and environment-variable names are explicit configuration. Secret
    values are read only when ``connect()`` is called, and redirects are disabled.
    Inject ``transport=httpx.MockTransport(...)`` for isolated verification.
    """

    kind = "rest"

    def __init__(
        self,
        name: str = "rest-output",
        *,
        url: str | None = None,
        url_env: str | None = "ONCOVERSE_REST_URL",
        enabled: bool = False,
        auth_header: str | None = None,
        auth_env: str | None = None,
        auth_scheme: str | None = "Bearer",
        headers: Mapping[str, str] | None = None,
        credential_headers: Mapping[str, str] | None = None,
        signature_env: str | None = None,
        signature_header: str = "X-OncoVerse-Signature-256",
        allow_query: bool = True,
        timeout: float = 10.0,
        transport: Any | None = None,
        client: Any | None = None,
        allow_sensitive_data: bool = False,
        rate_limit: RateLimitConfig | None = None,
        retry: RetryConfig | None = None,
        history_size: int = 100,
        max_payload_bytes: int = 64 * 1024,
    ) -> None:
        super().__init__(
            name, enabled=enabled, allow_sensitive_data=allow_sensitive_data,
            rate_limit=rate_limit, retry=retry, history_size=history_size,
            max_payload_bytes=max_payload_bytes,
        )
        if url is not None:
            url = validate_endpoint(url, allow_query=allow_query)
        if auth_env is not None and auth_header is None:
            auth_header = "Authorization"
        if auth_header is not None and not _HEADER_NAME.fullmatch(auth_header):
            raise AdapterConfigurationError("auth_header must be a valid HTTP header name")
        if auth_scheme is not None and (not isinstance(auth_scheme, str) or not auth_scheme.strip()):
            raise AdapterConfigurationError("auth_scheme must be a non-empty string or None")
        if not _HEADER_NAME.fullmatch(signature_header):
            raise AdapterConfigurationError("signature_header must be a valid HTTP header name")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise AdapterConfigurationError("timeout must be a positive finite number")
        if client is not None and transport is not None:
            raise AdapterConfigurationError("Pass either client or transport, not both")
        self._url = url
        self._url_env = url_env
        self._allow_query = bool(allow_query)
        self._auth_header = auth_header
        self._auth_env = auth_env
        self._auth_scheme = auth_scheme
        self._static_headers = _validate_headers(headers, name="headers")
        self._credential_headers = _validate_credential_headers(credential_headers)
        self._signature_env = signature_env
        self._signature_header = signature_header
        self._signing_secret: str | None = None
        self._auth_headers: dict[str, str] = {}
        self._timeout = float(timeout)
        self._transport = transport
        self._provided_client = client
        self._client: Any | None = None
        self._owns_client = False
        self._httpx: Any | None = None

    def _load_auth(self) -> dict[str, str]:
        headers = dict(self._static_headers)
        values: list[str] = []
        env_names: list[str] = []
        if self._auth_env is not None:
            value = read_env_credential(self._auth_env, required=True)
            assert value is not None
            headers[self._auth_header or "Authorization"] = f"{self._auth_scheme} {value}" if self._auth_scheme else value
            values.append(value)
            env_names.append(self._auth_env)
        for header, env_name in self._credential_headers.items():
            value = read_env_credential(env_name, required=True)
            assert value is not None
            headers[header] = value
            values.append(value)
            env_names.append(env_name)
        if self._signature_env is not None:
            self._signing_secret = read_env_credential(self._signature_env, required=True)
            assert self._signing_secret is not None
            values.append(self._signing_secret)
            env_names.append(self._signature_env)
        self._set_credentials(values, env_names=env_names)
        return headers

    def _resolve_url(self) -> str:
        if self._url is not None:
            return self._url
        value = read_env_credential(self._url_env, required=True)
        assert value is not None
        return validate_endpoint(value, allow_query=self._allow_query)

    def _connect(self) -> None:
        module = _httpx_module()
        self._auth_headers = self._load_auth()
        url = self._resolve_url()
        if self._provided_client is not None:
            self._client = self._provided_client
            self._owns_client = False
        else:
            self._client = module.Client(
                timeout=self._timeout, transport=self._transport,
                follow_redirects=False, headers=self._auth_headers,
            )
            self._owns_client = True
        self._httpx = module
        self._url = url

    def _disconnect(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
        self._client = None
        self._httpx = None
        self._signing_secret = None

    def _encode_body(self, message: BotMessage, event: Any | None) -> bytes:
        payload: dict[str, Any] = {"message": message.to_dict()}
        if event is not None:
            payload["event"] = event.to_dict()
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")

    def _request_headers(self, body: bytes) -> dict[str, str]:
        return {"Content-Type": "application/json", **self._auth_headers, **self._static_headers}

    def _send_prepared(self, message: BotMessage, event: Any | None, attempt: int) -> DeliveryResult:
        if self._client is None or self._httpx is None:
            raise DeliveryError("HTTP adapter is not connected")
        url = self._resolve_url()
        body = self._encode_body(message, event)
        headers = self._request_headers(body)
        try:
            response = self._client.post(url, content=body, headers=headers)
        except Exception as exc:
            transport_errors = tuple(
                error for error in (
                    getattr(self._httpx, "TimeoutException", None),
                    getattr(self._httpx, "TransportError", None),
                    getattr(self._httpx, "NetworkError", None),
                ) if isinstance(error, type)
            )
            if transport_errors and isinstance(exc, transport_errors):
                raise DeliveryError("HTTP destination transport failure", retryable=True) from exc
            raise DeliveryError("HTTP destination request failed") from exc
        status_code = int(response.status_code)
        if not 200 <= status_code < 300:
            retryable = status_code in self.retry.retry_statuses
            error_type = RateLimitError if status_code == 429 else DeliveryError
            raise error_type(
                f"HTTP destination returned status {status_code}", retryable=retryable,
                retry_after=_response_retry_after(response), status_code=status_code,
            )
        remote_id = response.headers.get("X-Request-Id") or response.headers.get("X-Message-Id")
        try:
            response_body = response.json()
            if isinstance(response_body, Mapping):
                candidate = response_body.get("id") or response_body.get("message_id")
                if isinstance(candidate, (str, int)):
                    remote_id = str(candidate)
        except (ValueError, TypeError):
            pass
        return DeliveryResult(
            destination=self.name, success=True, status="sent", status_code=status_code,
            remote_id=str(remote_id) if remote_id is not None else None,
        )

    def _status_details(self) -> dict[str, Any]:
        return {
            "endpoint": redacted_endpoint(self._url),
            "httpx_available": _httpx_available(),
            "auth_configured": bool(self._auth_headers),
            "signature_enabled": self._signature_env is not None,
        }


class WebhookAdapter(HTTPOutputAdapter):
    """Outgoing JSON webhook with optional HMAC-SHA256 request signing."""

    kind = "webhook"

    def __init__(self, name: str = "webhook", **kwargs: Any) -> None:
        kwargs.setdefault("url_env", "ONCOVERSE_WEBHOOK_URL")
        kwargs.setdefault("allow_query", False)
        super().__init__(name, **kwargs)

    def _request_headers(self, body: bytes) -> dict[str, str]:
        headers = super()._request_headers(body)
        if self._signing_secret is not None:
            digest = hmac.new(self._signing_secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
            headers[self._signature_header] = f"sha256={digest}"
        return headers


class RestOutputAdapter(HTTPOutputAdapter):
    """Explicitly configured generic REST JSON destination."""

    kind = "rest"


class MockBotAdapter(BotAdapter):
    """In-memory MOCK adapter. It validates payloads and never performs network I/O."""

    kind = "mock"
    supports_receive = True
    is_mock = True

    def __init__(self, name: str = "mock", **kwargs: Any) -> None:
        kwargs.setdefault("enabled", True)
        super().__init__(name, **kwargs)
        self.sent_messages: deque[BotMessage] = deque(maxlen=self.history_size)
        self.sent_events: deque[Any] = deque(maxlen=self.history_size)
        self._inbox: deque[BotMessage] = deque(maxlen=self.history_size)
        self._incoming_events: deque[Any] = deque(maxlen=self.history_size)

    @property
    def sent(self) -> list[BotMessage]:
        return list(self.sent_messages)

    def _connect(self) -> None:
        return None

    def _disconnect(self) -> None:
        return None

    def _send_prepared(self, message: BotMessage, event: Any | None, attempt: int) -> DeliveryResult:
        message_id = str(uuid4())
        self.sent_messages.append(deepcopy(message))
        if event is not None:
            self.sent_events.append(deepcopy(event))
        return DeliveryResult(
            destination=self.name, success=True, status="mock_sent", message_id=message_id,
            metadata={"mock": True, "external_send": False},
        )

    def inject_message(self, message: BotMessage | str | Mapping[str, Any], *, allow_sensitive_data: bool = False) -> BotMessage:
        if isinstance(message, BotMessage):
            selected = message
        elif isinstance(message, str):
            selected = BotMessage(text=message)
        elif isinstance(message, Mapping):
            selected = BotMessage(
                text=message.get("text", ""), recipient=message.get("recipient"),
                metadata=message.get("metadata", {}), event_id=message.get("event_id"),
            )
        else:
            raise AdapterConfigurationError("Mock input must be BotMessage, text, or a message mapping")
        sensitive = self.allow_sensitive_data and allow_sensitive_data
        clean = self._guard.prepare(selected.to_dict(), allow_sensitive_data=sensitive, secrets=self._secrets)
        validated = BotMessage(
            text=clean["text"], recipient=clean["recipient"], metadata=clean["metadata"], event_id=clean["event_id"],
        )
        self._inbox.append(validated)
        return validated

    def inject_event(self, event: Any, *, allow_sensitive_data: bool = False) -> Any:
        from .events import IntegrationEvent, coerce_event

        selected = coerce_event(event)
        sensitive = self.allow_sensitive_data and allow_sensitive_data
        clean = self._guard.prepare(selected.to_dict(), allow_sensitive_data=sensitive, secrets=self._secrets)
        validated = IntegrationEvent.from_mapping(clean)
        self._incoming_events.append(validated)
        self._inbox.append(BotMessage(text=validated.render_text(), event_id=validated.event_id, metadata={"event_type": validated.event_type}))
        return validated

    def receive(self, *, timeout: float | None = None) -> BotMessage | None:
        return self._inbox.popleft() if self._inbox else None

    def receive_event(self, *, timeout: float | None = None) -> Any | None:
        return self._incoming_events.popleft() if self._incoming_events else None

    def clear(self) -> None:
        self.sent_messages.clear()
        self.sent_events.clear()
        self._inbox.clear()
        self._incoming_events.clear()

    def _status_details(self) -> dict[str, Any]:
        return {
            "mock_notice": "MOCK ONLY: messages are retained in memory; nothing is sent externally",
            "buffered_incoming": len(self._inbox),
            "buffered_events": len(self._incoming_events),
        }


class TelegramBotAdapter(HTTPOutputAdapter):
    """Optional Telegram Bot API output using an environment-provided bot token."""

    kind = "telegram"
    _MAX_TEXT = 4096

    def __init__(
        self,
        name: str = "telegram",
        *,
        token_env: str | None = "ONCOVERSE_TELEGRAM_BOT_TOKEN",
        chat_id: str | None = None,
        chat_id_env: str | None = "ONCOVERSE_TELEGRAM_CHAT_ID",
        parse_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        if parse_mode not in {None, "HTML", "MarkdownV2"}:
            raise AdapterConfigurationError("Telegram parse_mode must be None, HTML, or MarkdownV2")
        if chat_id is not None and (not isinstance(chat_id, str) or not chat_id.strip()):
            raise AdapterConfigurationError("Telegram chat_id must be a non-empty string or None")
        kwargs.setdefault("enabled", False)
        super().__init__(
            name, url=None, url_env=None, auth_header=None, auth_env=None,
            credential_headers=None, **kwargs,
        )
        self._token_env = token_env
        self._token: str | None = None
        self._chat_id = chat_id
        self._chat_id_env = chat_id_env
        self._parse_mode = parse_mode

    def _load_auth(self) -> dict[str, str]:
        self._token = read_env_credential(self._token_env, required=True)
        assert self._token is not None
        if self._chat_id is None:
            self._chat_id = read_env_credential(self._chat_id_env, required=False)
        self._set_credentials([self._token], env_names=[self._token_env] if self._token_env else [])
        return {}

    def _resolve_url(self) -> str:
        if self._token is None:
            raise AuthenticationError("Telegram token is not configured")
        return f"https://api.telegram.org/bot{self._token}/sendMessage"

    def _encode_body(self, message: BotMessage, event: Any | None) -> bytes:
        recipient = message.recipient or self._chat_id
        if not recipient:
            raise AuthenticationError("Telegram delivery requires chat_id or ONCOVERSE_TELEGRAM_CHAT_ID")
        if len(message.text) > self._MAX_TEXT:
            raise DeliveryError(f"Telegram message exceeds {self._MAX_TEXT} characters")
        payload: dict[str, Any] = {"chat_id": recipient, "text": message.text}
        if self._parse_mode:
            payload["parse_mode"] = self._parse_mode
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")

    def _status_details(self) -> dict[str, Any]:
        return {
            "provider": "telegram", "endpoint": "https://api.telegram.org",
            "token_configured": self._token is not None,
            "chat_id_configured": bool(self._chat_id),
        }


class DiscordBotAdapter(HTTPOutputAdapter):
    """Discord webhook or bot-channel output; all credential material comes from env."""

    kind = "discord"
    _MAX_TEXT = 2000

    def __init__(
        self,
        name: str = "discord",
        *,
        mode: str = "webhook",
        webhook_url_env: str | None = "ONCOVERSE_DISCORD_WEBHOOK_URL",
        token_env: str | None = "ONCOVERSE_DISCORD_BOT_TOKEN",
        channel_id: str | None = None,
        channel_id_env: str | None = "ONCOVERSE_DISCORD_CHANNEL_ID",
        **kwargs: Any,
    ) -> None:
        if mode not in {"webhook", "bot"}:
            raise AdapterConfigurationError("Discord mode must be 'webhook' or 'bot'")
        if channel_id is not None and (not isinstance(channel_id, str) or not channel_id.isdigit()):
            raise AdapterConfigurationError("Discord channel_id must be a numeric snowflake string")
        kwargs.setdefault("enabled", False)
        super().__init__(
            name, url=None, url_env=None, auth_header=None, auth_env=None,
            credential_headers=None, **kwargs,
        )
        self._mode = mode
        self._webhook_url_env = webhook_url_env
        self._webhook_url: str | None = None
        self._token_env = token_env
        self._token: str | None = None
        self._channel_id = channel_id
        self._channel_id_env = channel_id_env

    def _load_auth(self) -> dict[str, str]:
        if self._mode == "webhook":
            self._webhook_url = read_env_credential(self._webhook_url_env, required=True)
            assert self._webhook_url is not None
            self._webhook_url = validate_endpoint(self._webhook_url, allow_query=False)
            self._set_credentials(
                [self._webhook_url], env_names=[self._webhook_url_env] if self._webhook_url_env else [],
            )
            return {}
        self._token = read_env_credential(self._token_env, required=True)
        assert self._token is not None
        if self._channel_id is None:
            self._channel_id = read_env_credential(self._channel_id_env, required=False)
        self._set_credentials([self._token], env_names=[self._token_env] if self._token_env else [])
        return {"Authorization": f"Bot {self._token}"}

    def _resolve_url(self) -> str:
        if self._mode == "webhook":
            if self._webhook_url is None:
                raise AuthenticationError("Discord webhook URL is not configured")
            return self._webhook_url
        if self._token is None:
            raise AuthenticationError("Discord bot token is not configured")
        if not self._channel_id:
            raise AuthenticationError("Discord bot delivery requires channel_id or ONCOVERSE_DISCORD_CHANNEL_ID")
        return f"https://discord.com/api/v10/channels/{self._channel_id}/messages"

    def _encode_body(self, message: BotMessage, event: Any | None) -> bytes:
        if len(message.text) > self._MAX_TEXT:
            raise DeliveryError(f"Discord message exceeds {self._MAX_TEXT} characters")
        payload = {"content": message.text, "allowed_mentions": {"parse": []}}
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")

    def _status_details(self) -> dict[str, Any]:
        endpoint = self._webhook_url if self._mode == "webhook" else "https://discord.com/api/v10"
        return {
            "provider": "discord", "mode": self._mode,
            "endpoint": redacted_endpoint(endpoint),
            "webhook_configured": self._webhook_url is not None,
            "token_configured": self._token is not None,
            "channel_id_configured": bool(self._channel_id),
        }


__all__ = [
    "DiscordBotAdapter", "HTTPOutputAdapter", "MockBotAdapter", "RestOutputAdapter",
    "TelegramBotAdapter", "WebhookAdapter",
]
