"""Optional BrainFlow board adapter with honest hardware requirements."""

from __future__ import annotations

import math
import time
from typing import Any, Iterable

import numpy as np

from .base import BaseBCIDevice, ChannelInfo, DeviceInfo, StreamChunk
from .dependencies import require_optional
from .exceptions import BCIConnectionError


class BrainFlowDevice(BaseBCIDevice):
    """Connect to an explicitly selected BrainFlow board and read raw EEG."""

    backend = "brainflow"

    def __init__(
        self,
        board_id: int,
        *,
        serial_port: str | None = None,
        serial_number: str | None = None,
        mac_address: str | None = None,
        ip_address: str | None = None,
        other_info: str | None = None,
        channels: Iterable[str] | None = None,
        sampling_rate: float | None = None,
        units: str = "µV",
        chunk_size: int = 256,
        buffer_size: int = 450_000,
        streamer_params: str | None = None,
    ) -> None:
        if isinstance(board_id, bool):
            raise TypeError("board_id must be an integer or BrainFlow board enum")
        try:
            board = int(board_id)
        except (TypeError, ValueError) as exc:
            raise TypeError("board_id must be an integer or BrainFlow board enum") from exc
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(buffer_size, bool) or not isinstance(buffer_size, int) or buffer_size < 1:
            raise ValueError("buffer_size must be a positive integer")
        self.board_id = board
        self.serial_port = serial_port
        self.serial_number = serial_number
        self.mac_address = mac_address
        self.ip_address = ip_address
        self.other_info = other_info
        self.chunk_size = chunk_size
        self.buffer_size = buffer_size
        self.streamer_params = streamer_params
        self._board: Any = None
        self._eeg_indices: tuple[int, ...] = ()
        self._timestamp_index: int | None = None
        self._last_timestamp = time.time()
        channel_names = tuple(channels or ())
        rate = float(sampling_rate or 0.0)
        info = DeviceInfo(
            device_id=f"brainflow:{board}",
            name=f"BrainFlow board {board}",
            backend=self.backend,
            manufacturer="BrainFlow-compatible",
            model=str(board_id),
            serial_number=serial_number,
            connection="brainflow",
            sampling_rate=rate,
            channels=tuple(
                ChannelInfo(name, index=index, units=units)
                for index, name in enumerate(channel_names)
            ),
            units=units,
            metadata={"connected": False, "board_id": board, "hardware_required": True},
        )
        super().__init__(info)

    @classmethod
    def discover(cls, **kwargs: Any) -> list[DeviceInfo]:
        # BrainFlow's board IDs are capabilities, not evidence of attached
        # hardware. Do not fabricate discoverable/connected devices.
        return []

    def _connect(self) -> DeviceInfo:
        brainflow = require_optional("brainflow")
        BoardShim = brainflow.BoardShim
        params = brainflow.BrainFlowInputParams()
        for attribute, value in (
            ("serial_port", self.serial_port),
            ("serial_number", self.serial_number),
            ("mac_address", self.mac_address),
            ("ip_address", self.ip_address),
            ("other_info", self.other_info),
        ):
            if value is not None and hasattr(params, attribute):
                setattr(params, attribute, value)
        board = BoardShim(board_id=self.board_id, input_params=params)
        try:
            board.prepare_session()
            eeg_indices = tuple(int(index) for index in board.get_eeg_channels(self.board_id))
            if not eeg_indices:
                raise BCIConnectionError("BrainFlow board exposes no EEG channels")
            rate = float(board.get_sampling_rate(self.board_id))
            if not math.isfinite(rate) or rate <= 0:
                raise BCIConnectionError("BrainFlow returned an invalid EEG sampling rate")
            description = {}
            try:
                description = board.get_board_descr(self.board_id, self.serial_port or "") or {}
            except Exception:
                pass
            names = list(description.get("eeg_names", ()))
            if len(names) != len(eeg_indices):
                names = [f"EEG{index + 1}" for index in range(len(eeg_indices))]
            unit_values = description.get("eeg_units", self.info.units)
            if isinstance(unit_values, (list, tuple)):
                units = str(unit_values[0]) if unit_values else self.info.units
            else:
                units = str(unit_values or self.info.units)
            try:
                timestamp_index = int(board.get_timestamp_channel(self.board_id))
            except Exception:
                timestamp_index = None
            self._eeg_indices = eeg_indices
            self._timestamp_index = timestamp_index
            self._board = board
            return DeviceInfo(
                device_id=self.info.device_id,
                name=self.info.name,
                backend=self.backend,
                manufacturer="BrainFlow-compatible",
                model=self.info.model,
                serial_number=self.serial_number,
                connection="brainflow",
                sampling_rate=rate,
                channels=tuple(
                    ChannelInfo(name, index=index, units=units)
                    for index, name in enumerate(names)
                ),
                units=units,
                metadata={"connected": True, "board_id": self.board_id, "hardware_required": True},
            )
        except Exception as exc:
            try:
                board.release_session()
            except Exception:
                pass
            if isinstance(exc, BCIConnectionError):
                raise
            raise BCIConnectionError(f"BrainFlow hardware connection failed: {exc}") from exc

    def _disconnect(self) -> None:
        board, self._board = self._board, None
        if board is not None:
            try:
                board.release_session()
            except Exception as exc:
                raise BCIConnectionError(f"BrainFlow release_session failed: {exc}") from exc
        return None

    def _start(self) -> None:
        if self._board is None:
            raise BCIConnectionError("BrainFlow board is not prepared")
        kwargs: dict[str, Any] = {"buffer_size": self.buffer_size}
        if self.streamer_params is not None:
            kwargs["streamer_params"] = self.streamer_params
        self._board.start_stream(**kwargs)
        self._last_timestamp = time.time()
        return None

    def _stop(self) -> None:
        if self._board is not None:
            self._board.stop_stream()
        return None

    def _read_chunk(self, timeout: float | None = None) -> StreamChunk | None:
        if self._board is None:
            raise BCIConnectionError("BrainFlow board is not prepared")
        try:
            if hasattr(self._board, "get_current_board_data"):
                data = self._board.get_current_board_data(self.chunk_size)
            else:
                data = self._board.get_board_data()
        except Exception as exc:
            raise BCIConnectionError(f"BrainFlow acquisition failed: {exc}") from exc
        if data is None:
            return None
        matrix = np.asarray(data)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            return None
        values = np.asarray(matrix[list(self._eeg_indices), :], dtype=np.float64).T
        if values.shape[0] == 0:
            return None
        if self._timestamp_index is not None and self._timestamp_index < matrix.shape[0]:
            timestamps = np.asarray(matrix[self._timestamp_index, :], dtype=np.float64)
        else:
            timestamps = self._last_timestamp + np.arange(1, values.shape[0] + 1) / self.sampling_rate
        self._last_timestamp = float(timestamps[-1])
        return StreamChunk(
            values, self.sampling_rate, timestamps, self.channel_names, self.units,
            self._take_pending_markers(),
        )


BrainFlowBCIDevice = BrainFlowDevice


__all__ = ["BrainFlowBCIDevice", "BrainFlowDevice"]
