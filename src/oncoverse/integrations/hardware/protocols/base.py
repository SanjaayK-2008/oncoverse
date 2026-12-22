from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
import hashlib
import math
import threading
from typing import Any, Callable, Sequence

from ..base import BaseHardwareDevice
from ..contracts import (
    DeviceCapabilities, DeviceInfo, DiscoveryResult, HardwareConfiguration, ProtocolType, Sample, Timestamp,
)
from ..errors import (
    DeviceConnectionError, DeviceStateError, HardwareConfigurationError, HardwareError,
    ProtocolError, ReadError,
)
from .config import as_configuration, bounded_payload
from .decoding import SampleDecoder, decoder_from_config


class Transport(ABC):
    """Minimal read-only transport interface; there is deliberately no send/write method."""

    @property
    @abstractmethod
    def protocol(self) -> ProtocolType:
        ...

    @property
    @abstractmethod
    def connected(self) -> bool:
        ...

    @abstractmethod
    def connect(self, timeout: float | None = None) -> None:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def read(self, timeout: float | None = None) -> bytes:
        ...


class _CallableDecoder:
    def __init__(self, function: Callable[..., Sample]):
        self.function = function

    def decode(self, payload: bytes, *, device_id: str, received_at: Timestamp | None = None) -> Sample:
        return self.function(payload, device_id=device_id, received_at=received_at)


class ProtocolDevice(BaseHardwareDevice):
    """Read-only hardware device backed by a real transport and bounded decoder."""

    protocol = ProtocolType.MOCK

    def __init__(
        self,
        configuration: HardwareConfiguration | dict[str, Any],
        *,
        info: DeviceInfo | None = None,
        capabilities: DeviceCapabilities | None = None,
        decoder: SampleDecoder | Callable[..., Sample] | None = None,
        transport: Transport | None = None,
    ):
        self._config = as_configuration(configuration)
        if self._config.transport != self.protocol:
            raise HardwareConfigurationError(
                f"{type(self).__name__} requires transport {self.protocol.value!r}"
            )
        if capabilities is None:
            capabilities = DeviceCapabilities(
                readable=True, streamable=True, discoverable=True,
                max_message_bytes=self._config.max_message_bytes,
            )
        elif capabilities.supports_commands:
            raise HardwareConfigurationError("ProtocolDevice is read-only and cannot enable commands")
        else:
            capabilities = replace(capabilities, max_message_bytes=self._config.max_message_bytes)
        if not capabilities.readable:
            raise HardwareConfigurationError("ProtocolDevice requires readable=True")
        digest = hashlib.sha256(self._config.endpoint.encode("utf-8")).hexdigest()[:12]
        device_id = self._config.device_id or f"{self.protocol.value}-{digest}"
        if info is None:
            name = self._config.options.get("name", device_id)
            info = DeviceInfo(
                device_id=device_id,
                name=name,
                transport=self.protocol,
                address=self._config.endpoint,
                synthetic=False,
            )
        if info.transport != self.protocol or info.device_id != device_id:
            raise HardwareConfigurationError("DeviceInfo transport/device_id must match the configuration")
        if info.synthetic:
            raise HardwareConfigurationError("A real protocol adapter cannot be configured as synthetic")
        if decoder is None:
            decoder = decoder_from_config(self._config)
        elif not hasattr(decoder, "decode"):
            if not callable(decoder):
                raise HardwareConfigurationError("decoder must implement decode() or be callable")
            decoder = _CallableDecoder(decoder)
        self._decoder = decoder
        self._read_lock = threading.RLock()
        self._transport = transport if transport is not None else self._make_transport()
        if transport is not None and not isinstance(transport, Transport):
            raise HardwareConfigurationError("transport must implement the Transport interface")
        super().__init__(
            info=info,
            capabilities=capabilities,
            buffer_size=self._config.buffer_size,
            synthetic=False,
            configuration=self._config,
        )

    @property
    def transport(self) -> Transport:
        return self._transport

    def _open(self, timeout: float | None) -> None:
        try:
            self._transport.connect(timeout=timeout)
        except HardwareError:
            raise
        except Exception as exc:
            raise DeviceConnectionError(
                f"{self.protocol.value} connection failed: {type(exc).__name__}: {exc}"
            ) from exc

    def _close(self) -> None:
        self._transport.disconnect()

    def read(self, *, timeout: float | None = None) -> Sample:
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0
        ):
            raise HardwareConfigurationError("timeout must be a positive finite number or None")
        with self._status_lock:
            if not self.status.connected:
                raise DeviceStateError("Device must be connected before reading")
        with self._read_lock:
            try:
                payload = self._transport.read(timeout=timeout)
                payload = bounded_payload(payload, self._config.max_message_bytes)
                if not payload:
                    raise ProtocolError("Transport returned an empty sample payload")
                sample = self._decoder.decode(
                    payload, device_id=self.info.device_id, received_at=Timestamp.now()
                )
                if sample.synthetic:
                    raise ProtocolError("Synthetic payloads are not accepted by real protocol adapters")
                if sample.device_id != self.info.device_id:
                    raise ProtocolError("Decoded sample device_id does not match the configured device")
                self._clear_error()
                return self._record_sample(sample)
            except HardwareError as exc:
                if isinstance(exc, DeviceConnectionError):
                    self._record_error(exc)
                else:
                    self._note_error(exc)
                raise
            except Exception as exc:
                wrapped = ReadError(f"{self.protocol.value} read failed: {type(exc).__name__}: {exc}")
                self._note_error(wrapped)
                raise wrapped from exc

    @classmethod
    def discover(
        cls, configurations: Sequence[HardwareConfiguration] = (), *, timeout: float | None = None
    ) -> DiscoveryResult:
        from ..discovery import discover_configured

        return discover_configured(cls, tuple(configurations), timeout=timeout)

    def _make_transport(self) -> Transport:
        raise NotImplementedError


__all__ = ["ProtocolDevice", "Transport"]
