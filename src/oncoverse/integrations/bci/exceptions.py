"""Errors raised by the general-purpose BCI integration layer."""

from __future__ import annotations

from ...core.exceptions import OncoVerseError


class BCIError(OncoVerseError):
    """Base class for BCI integration failures."""


class BCIConnectionError(BCIError):
    """A device could not be discovered, opened, or read."""


class BCIAcquisitionError(BCIError):
    """Acquisition failed or produced an invalid stream."""


class BCIRecordingError(BCIError, ValueError):
    """A recording could not be created, validated, or loaded."""


class BCIProtocolError(BCIError, ValueError):
    """An experimental protocol configuration is invalid."""


# Short aliases are convenient for callers while retaining the BCI prefix in
# the canonical names.
ConnectionError = BCIConnectionError
AcquisitionError = BCIAcquisitionError
RecordingError = BCIRecordingError
ProtocolError = BCIProtocolError


__all__ = [
    "AcquisitionError", "BCIError", "BCIAcquisitionError", "BCIConnectionError",
    "BCIProtocolError", "BCIRecordingError", "ConnectionError", "ProtocolError",
    "RecordingError",
]
