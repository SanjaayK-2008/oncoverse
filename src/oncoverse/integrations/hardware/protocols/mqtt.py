from __future__ import annotations

import queue
import threading
from typing import Any

from ..buffers import BoundedQueue
from .._optional import dependency_status, require_dependency
from ..contracts import ProtocolType
from ..errors import (
    DeviceConnectionError, HardwareConfigurationError, HardwareTimeoutError, ReadError,
)
from .base import ProtocolDevice, Transport
from .config import bool_option, endpoint_host_port, positive_int


def mqtt_dependency_status() -> dict[str, Any]:
    return dependency_status("paho-mqtt", "paho.mqtt", "MQTT device subscriptions").to_dict()


class MQTTTransport(Transport):
    """Subscribe-only MQTT transport. It deliberately exposes no publish method."""

    def __init__(self, configuration: Any):
        self._config = configuration
        self._host, self._port = endpoint_host_port(configuration)
        topics = configuration.options.get("topics", ())
        if not isinstance(topics, (list, tuple)) or not topics or any(
            not isinstance(topic, str) or not topic.strip() or "\x00" in topic for topic in topics
        ):
            raise HardwareConfigurationError("MQTT topics must be a non-empty sequence of topic strings")
        self._topics = tuple(topics)
        qos = configuration.options.get("qos", 0)
        if isinstance(qos, bool) or qos not in {0, 1}:
            raise HardwareConfigurationError("MQTT qos must be 0 or 1")
        self._qos = qos
        self._keepalive = positive_int(configuration.options.get("keepalive", 60), "keepalive", maximum=3600)
        self._client_id = configuration.options.get("client_id")
        if self._client_id is not None and not isinstance(self._client_id, str):
            raise HardwareConfigurationError("MQTT client_id must be a string or None")
        self._username = configuration.options.get("username")
        self._password = configuration.options.get("password")
        if self._username is not None and not isinstance(self._username, str):
            raise HardwareConfigurationError("MQTT username must be a string or None")
        if self._password is not None and not isinstance(self._password, str):
            raise HardwareConfigurationError("MQTT password must be a string or None")
        self._tls = bool_option(configuration.options.get("tls", False), "tls")
        self._tls_insecure = bool_option(configuration.options.get("tls_insecure", False), "tls_insecure")
        self._ca_certs = configuration.options.get("ca_certs")
        if self._ca_certs is not None and not isinstance(self._ca_certs, str):
            raise HardwareConfigurationError("MQTT ca_certs must be a path string or None")
        self._client: Any | None = None
        self._messages: BoundedQueue[bytes] = BoundedQueue(configuration.buffer_size)
        self._connected_event = threading.Event()
        self._subscribed_event = threading.Event()
        self._lock = threading.RLock()
        self._error: str | None = None
        self._closing = False

    @property
    def protocol(self) -> ProtocolType:
        return ProtocolType.MQTT

    @property
    def connected(self) -> bool:
        return self._client is not None and self._connected_event.is_set() and not self._closing

    def _on_connect(self, client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        code = getattr(reason_code, "value", reason_code)
        if code != 0:
            self._error = f"MQTT broker rejected the connection ({reason_code})"
            self._connected_event.set()
            return
        result, _ = client.subscribe([(topic, self._qos) for topic in self._topics])
        if result != 0:
            self._error = f"MQTT subscription failed with code {result}"
            self._connected_event.set()

    def _on_subscribe(self, client: Any, userdata: Any, mid: Any, granted_qos: Any, properties: Any = None) -> None:
        values = granted_qos if isinstance(granted_qos, (list, tuple)) else [granted_qos]
        for value in values:
            if getattr(value, "is_failure", False) or value == 128:
                self._error = "MQTT broker rejected one or more subscriptions"
                break
        self._subscribed_event.set()
        self._connected_event.set()

    def _on_disconnect(
        self,
        client: Any,
        userdata: Any,
        disconnect_flags: Any = None,
        reason_code: Any = None,
        properties: Any = None,
    ) -> None:
        self._connected_event.clear()
        if reason_code is None:
            reason_code = disconnect_flags
        if not self._closing and reason_code is not None and getattr(reason_code, "value", reason_code) != 0:
            self._error = f"MQTT disconnected unexpectedly ({reason_code})"

    def _on_message(self, client: Any, userdata: Any, message: Any) -> None:
        payload = bytes(message.payload)
        if len(payload) > self._config.max_message_bytes:
            self._error = "MQTT message exceeded max_message_bytes and was discarded"
            return
        self._messages.put(payload)

    def connect(self, timeout: float | None = None) -> None:
        if self.connected:
            return
        require_dependency("paho-mqtt", "paho.mqtt", "MQTT device subscriptions")
        try:
            from paho.mqtt import client as mqtt_client
        except Exception as exc:
            raise DeviceConnectionError(f"Could not import MQTT client: {exc}") from exc
        self._error = None
        self._closing = False
        self._connected_event.clear()
        self._subscribed_event.clear()
        self._messages.clear()
        try:
            callback_version = getattr(mqtt_client.Client, "CallbackAPIVersion", None)
            if callback_version is not None and hasattr(callback_version, "VERSION2"):
                client = mqtt_client.Client(
                    callback_api_version=callback_version.VERSION2,
                    client_id=self._client_id,
                    clean_session=True,
                )
            else:
                client = mqtt_client.Client(client_id=self._client_id, clean_session=True)
            client.on_connect = self._on_connect
            client.on_subscribe = self._on_subscribe
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            if self._username is not None:
                client.username_pw_set(self._username, self._password)
            if self._tls:
                client.tls_set(ca_certs=self._ca_certs)
                client.tls_insecure_set(self._tls_insecure)
            wait = self._config.timeout if timeout is None else timeout
            if hasattr(client, "connect_timeout"):
                client.connect_timeout = wait
            self._client = client
            client.connect(self._host, self._port, self._keepalive)
            client.loop_start()
        except Exception as exc:
            self._safe_close()
            raise DeviceConnectionError(f"MQTT connection failed: {type(exc).__name__}: {exc}") from exc
        if not self._connected_event.wait(wait):
            self._safe_close()
            raise HardwareTimeoutError("Timed out waiting for MQTT connection/subscription acknowledgement")
        if self._error is not None:
            self._safe_close()
            raise DeviceConnectionError(self._error)
        if not self._subscribed_event.is_set():
            self._safe_close()
            raise HardwareTimeoutError("Timed out waiting for MQTT subscription acknowledgement")

    def _safe_close(self) -> None:
        client, self._client = self._client, None
        self._closing = True
        self._connected_event.clear()
        if client is not None:
            try:
                client.disconnect()
            except Exception:
                pass
            try:
                client.loop_stop()
            except Exception:
                pass

    def disconnect(self) -> None:
        with self._lock:
            self._safe_close()

    def read(self, timeout: float | None = None) -> bytes:
        if not self.connected:
            raise DeviceConnectionError("MQTT client is not connected")
        try:
            return self._messages.get(timeout=self._config.read_timeout if timeout is None else timeout)
        except queue.Empty as exc:
            raise HardwareTimeoutError("MQTT read timed out") from exc
        except Exception as exc:
            raise ReadError(f"MQTT read failed: {exc}") from exc


class MQTTDevice(ProtocolDevice):
    protocol = ProtocolType.MQTT

    def _make_transport(self) -> MQTTTransport:
        return MQTTTransport(self._config)


__all__ = ["MQTTDevice", "MQTTTransport", "mqtt_dependency_status"]
