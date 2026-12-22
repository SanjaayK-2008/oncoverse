from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from typing import Any, Protocol, runtime_checkable

from ..contracts import Reading, ReadingQuality, Sample, Timestamp
from ..errors import HardwareConfigurationError, ProtocolError
from .config import bounded_payload, positive_int


@runtime_checkable
class SampleDecoder(Protocol):
    def decode(self, payload: bytes, *, device_id: str, received_at: Timestamp | None = None) -> Sample:
        ...


def _timestamp(value: Any, fallback: Timestamp) -> Timestamp:
    if value is None:
        return fallback
    try:
        if isinstance(value, bool):
            raise ValueError("boolean timestamp")
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                raise ValueError("non-finite timestamp")
            return Timestamp(datetime.fromtimestamp(float(value), tz=timezone.utc))
        if isinstance(value, str):
            return Timestamp(datetime.fromisoformat(value.replace("Z", "+00:00")))
    except (ValueError, OverflowError, OSError) as exc:
        raise ProtocolError(f"Invalid sample timestamp: {exc}") from exc
    raise ProtocolError("Sample timestamp must be an ISO string or Unix timestamp")


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number {value!r} is not allowed")


class JsonSampleDecoder:
    def __init__(self, *, max_message_bytes: int = 65536):
        self.max_message_bytes = positive_int(max_message_bytes, "max_message_bytes", maximum=16 * 1024 * 1024)

    def decode(self, payload: bytes, *, device_id: str, received_at: Timestamp | None = None) -> Sample:
        bounded_payload(payload, self.max_message_bytes)
        try:
            document = json.loads(payload.decode("utf-8"), parse_constant=_reject_constant)
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"Invalid JSON sample: {exc}") from exc
        if not isinstance(document, dict):
            raise ProtocolError("JSON sample must be an object")
        raw_readings = document.get("readings")
        if not isinstance(raw_readings, (list, dict)) or not raw_readings:
            raise ProtocolError("JSON sample must contain a non-empty readings object or list")
        timestamp = _timestamp(document.get("timestamp"), received_at or Timestamp.now())
        entries: list[tuple[Any, Any]] = []
        if isinstance(raw_readings, dict):
            entries = list(raw_readings.items())
        else:
            for item in raw_readings:
                if not isinstance(item, dict) or "name" not in item or "value" not in item:
                    raise ProtocolError("Each JSON reading must contain name and value")
                entries.append((item["name"], item))
        readings: list[Reading] = []
        for raw_name, raw_value in entries:
            if isinstance(raw_value, dict):
                if "value" not in raw_value:
                    raise ProtocolError(f"Reading {raw_name!r} is missing value")
                value = raw_value["value"]
                unit = raw_value.get("unit")
                quality = raw_value.get("quality", ReadingQuality.VALID.value)
                reading_timestamp = _timestamp(raw_value.get("timestamp"), timestamp)
            else:
                value, unit, quality, reading_timestamp = raw_value, None, ReadingQuality.VALID.value, timestamp
            try:
                readings.append(Reading(
                    name=raw_name, value=value, unit=unit, quality=ReadingQuality(quality),
                    timestamp=reading_timestamp,
                ))
            except (TypeError, ValueError, HardwareConfigurationError) as exc:
                raise ProtocolError(f"Invalid reading {raw_name!r}: {exc}") from exc
        sequence = document.get("sequence", 0)
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ProtocolError("JSON sample sequence must be a non-negative integer")
        synthetic = document.get("synthetic", False)
        if not isinstance(synthetic, bool):
            raise ProtocolError("JSON sample synthetic flag must be a boolean")
        metadata = document.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ProtocolError("JSON sample metadata must be an object")
        try:
            return Sample(
                device_id=device_id, timestamp=timestamp, readings=tuple(readings), sequence=sequence,
                raw=payload, synthetic=synthetic, metadata=metadata,
            )
        except (TypeError, ValueError, HardwareConfigurationError) as exc:
            raise ProtocolError(f"Invalid JSON sample: {exc}") from exc


class DelimitedSampleDecoder:
    def __init__(
        self,
        channels: tuple[str, ...],
        *,
        delimiter: str = ",",
        encoding: str = "utf-8",
        max_message_bytes: int = 65536,
    ):
        if not channels or any(not isinstance(item, str) or not item.strip() for item in channels):
            raise HardwareConfigurationError("channels must contain non-empty names")
        if not isinstance(delimiter, str) or not delimiter or delimiter in {"\r", "\n"}:
            raise HardwareConfigurationError("delimiter must be a non-empty single-line string")
        if not isinstance(encoding, str) or not encoding:
            raise HardwareConfigurationError("encoding must be a non-empty string")
        self.channels = tuple(channels)
        self.delimiter = delimiter
        self.encoding = encoding
        self.max_message_bytes = positive_int(max_message_bytes, "max_message_bytes", maximum=16 * 1024 * 1024)

    def decode(self, payload: bytes, *, device_id: str, received_at: Timestamp | None = None) -> Sample:
        bounded_payload(payload, self.max_message_bytes)
        try:
            text = payload.decode(self.encoding).strip("\r\n")
        except (UnicodeDecodeError, LookupError) as exc:
            raise ProtocolError(f"Cannot decode delimited sample: {exc}") from exc
        values = text.split(self.delimiter)
        if len(values) != len(self.channels):
            raise ProtocolError(f"Expected {len(self.channels)} values, received {len(values)}")
        timestamp = received_at or Timestamp.now()
        readings: list[Reading] = []
        for channel, raw_value in zip(self.channels, values):
            try:
                value = float(raw_value.strip())
            except ValueError as exc:
                raise ProtocolError(f"Reading {channel!r} is not numeric") from exc
            if not math.isfinite(value):
                raise ProtocolError(f"Reading {channel!r} must be finite")
            readings.append(Reading(channel, value, timestamp=timestamp))
        return Sample(device_id=device_id, timestamp=timestamp, readings=tuple(readings), raw=payload)


class RawSampleDecoder:
    def __init__(self, *, encoding: str = "utf-8", max_message_bytes: int = 65536):
        if not isinstance(encoding, str) or not encoding:
            raise HardwareConfigurationError("encoding must be a non-empty string")
        self.encoding = encoding
        self.max_message_bytes = positive_int(max_message_bytes, "max_message_bytes", maximum=16 * 1024 * 1024)

    def decode(self, payload: bytes, *, device_id: str, received_at: Timestamp | None = None) -> Sample:
        bounded_payload(payload, self.max_message_bytes)
        try:
            value: str | None = payload.decode(self.encoding)
        except (UnicodeDecodeError, LookupError):
            value = None
        timestamp = received_at or Timestamp.now()
        return Sample(
            device_id=device_id,
            timestamp=timestamp,
            readings=(Reading("raw", value, timestamp=timestamp),),
            raw=payload,
        )


def decoder_from_config(configuration: Any) -> SampleDecoder:
    options = configuration.options
    encoding = options.get("encoding", "utf-8")
    maximum = configuration.max_message_bytes
    kind = options.get("format", "json" if configuration.transport.value in {"http", "websocket", "mqtt"} else "raw")
    if kind == "json":
        return JsonSampleDecoder(max_message_bytes=maximum)
    if kind == "raw":
        return RawSampleDecoder(encoding=encoding, max_message_bytes=maximum)
    if kind == "delimited":
        channels = options.get("channels", ())
        if not isinstance(channels, (list, tuple)) or not channels:
            raise HardwareConfigurationError("Delimited decoding requires a non-empty options.channels sequence")
        return DelimitedSampleDecoder(
            tuple(channels), delimiter=options.get("delimiter", ","), encoding=encoding,
            max_message_bytes=maximum,
        )
    raise HardwareConfigurationError("options.format must be 'json', 'delimited', or 'raw'")


__all__ = [
    "DelimitedSampleDecoder", "JsonSampleDecoder", "RawSampleDecoder", "SampleDecoder",
    "decoder_from_config",
]
