from __future__ import annotations

from functools import partial
from typing import Any

from .contracts import HardwareConfiguration
from .discovery import discover_configured, discover_serial
from .protocols.ble import BLEDevice, ble_dependency_status
from .protocols.http import HTTPDevice
from .protocols.mqtt import MQTTDevice, mqtt_dependency_status
from .protocols.serial import SerialDevice, serial_dependency_status
from .protocols.tcp import TCPDevice
from .protocols.udp import UDPDevice
from .protocols.websocket import WebSocketDevice, websocket_dependency_status
from .registry import DEVICE_ADAPTERS, register_device_adapter
from .mock import MockHardwareDevice


register_device_adapter(
    "serial", SerialDevice,
    description="Read-only serial and USB-serial adapter (pyserial).",
    discoverer=discover_serial, status_provider=serial_dependency_status,
)
register_device_adapter(
    "tcp", TCPDevice,
    description="Read-only framed TCP adapter; discovery requires explicit host:port endpoints.",
    discoverer=partial(discover_configured, TCPDevice),
)
register_device_adapter(
    "udp", UDPDevice,
    description="Read-only connected UDP adapter; sends only the configured read probe.",
    discoverer=partial(discover_configured, UDPDevice),
)
register_device_adapter(
    "http", HTTPDevice,
    description="Read-only GET/HEAD HTTP adapter with bounded responses and redirects disabled.",
    discoverer=partial(discover_configured, HTTPDevice),
)
register_device_adapter(
    "websocket", WebSocketDevice,
    description="Read-only WebSocket client (websockets).",
    discoverer=partial(discover_configured, WebSocketDevice),
    status_provider=websocket_dependency_status,
)
register_device_adapter(
    "mqtt", MQTTDevice,
    description="Subscribe-only MQTT adapter (paho-mqtt).",
    discoverer=partial(discover_configured, MQTTDevice),
    status_provider=mqtt_dependency_status,
)
register_device_adapter(
    "ble", BLEDevice,
    description="Explicit-address BLE reader (bleak); no scanning or writes.",
    discoverer=partial(discover_configured, BLEDevice),
    status_provider=ble_dependency_status,
)


def _mock_factory(configuration: HardwareConfiguration, **kwargs: Any) -> MockHardwareDevice:
    options = dict(configuration.options)
    readings = options.pop("readings", None)
    return MockHardwareDevice(readings, configuration=configuration, **options, **kwargs)


register_device_adapter(
    "mock", _mock_factory,
    description="Deterministic synthetic in-process device for tests; never real hardware.",
)


__all__ = ["DEVICE_ADAPTERS"]
