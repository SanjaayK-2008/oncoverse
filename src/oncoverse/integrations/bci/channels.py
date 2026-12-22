"""Channel selection, renaming, ordering, and explicit unit conversion."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Sequence

import numpy as np

from .base import ChannelInfo, StreamChunk


_UNIT_SCALE_TO_MICROVOLTS: dict[str, float] = {
    "v": 1_000_000.0,
    "mv": 1_000.0,
    "uv": 1.0,
    "µv": 1.0,
    "μv": 1.0,
    "nv": 0.001,
}


def _canonical_label(value: str) -> str:
    return "".join(character for character in value.strip().lower() if character.isalnum())


def convert_channel_units(
    samples: np.ndarray,
    source_units: str | Sequence[str],
    target_units: str,
) -> np.ndarray:
    """Convert voltage units without filtering or changing sample values otherwise."""
    values = np.asarray(samples)
    if values.ndim != 2 or values.dtype.kind not in "biuf":
        raise ValueError("samples must be a numeric (samples, channels) array")
    if not isinstance(target_units, str):
        raise TypeError("target_units must be a string")
    target_key = _canonical_label(target_units)
    if target_key not in _UNIT_SCALE_TO_MICROVOLTS:
        raise ValueError(f"unsupported voltage unit: {target_units!r}")
    if isinstance(source_units, str):
        sources = [source_units] * values.shape[1]
    else:
        sources = list(source_units)
        if len(sources) != values.shape[1]:
            raise ValueError("source_units must contain one unit per channel")
    factors = []
    for unit in sources:
        if not isinstance(unit, str):
            raise TypeError("source units must be strings")
        key = _canonical_label(unit)
        if key not in _UNIT_SCALE_TO_MICROVOLTS:
            raise ValueError(f"unsupported voltage unit: {unit!r}")
        factors.append(_UNIT_SCALE_TO_MICROVOLTS[key] / _UNIT_SCALE_TO_MICROVOLTS[target_key])
    return values.astype(np.float64, copy=False) * np.asarray(factors, dtype=np.float64)[None, :]


@dataclass(frozen=True)
class ChannelMapping:
    """Ordered mapping from source channel labels to output labels."""

    source: tuple[str, ...]
    target: tuple[str, ...]

    def __post_init__(self) -> None:
        source, target = tuple(self.source), tuple(self.target)
        if len(source) != len(target) or not source:
            raise ValueError("source and target must be non-empty and have equal lengths")
        if len(set(source)) != len(source) or len(set(target)) != len(target):
            raise ValueError("source and target channel labels must be unique")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)


class ChannelMapper:
    """Map vendor channel names to a stable experimental channel layout."""

    def __init__(
        self,
        source_channels: Iterable[str] | Sequence[ChannelInfo],
        mapping: Mapping[str, str] | Sequence[str] | None = None,
        *,
        drop: Iterable[str] = (),
        output_units: str | None = None,
    ) -> None:
        source = tuple(
            channel.name if isinstance(channel, ChannelInfo) else str(channel)
            for channel in source_channels
        )
        if not source or len(set(source)) != len(source):
            raise ValueError("source_channels must be non-empty and unique")
        self.source_channels = source
        self._source_lookup = {_canonical_label(name): name for name in source}
        dropped = {_canonical_label(str(name)) for name in drop}
        unknown_drop = dropped.difference(self._source_lookup)
        if unknown_drop:
            raise ValueError(f"drop contains unknown channels: {sorted(unknown_drop)}")
        if isinstance(mapping, Mapping):
            selected = list(mapping.keys())
            targets = list(mapping.values())
        elif mapping is None:
            selected = [name for name in source if _canonical_label(name) not in dropped]
            targets = list(selected)
        else:
            selected = list(source)
            targets = list(mapping)
            if len(targets) != len(source):
                raise ValueError("sequence mapping must contain one output label per source channel")
        resolved_source: list[str] = []
        resolved_target: list[str] = []
        for requested, target in zip(selected, targets):
            key = _canonical_label(str(requested))
            if key not in self._source_lookup:
                raise ValueError(f"mapping references unknown source channel: {requested!r}")
            if key in dropped:
                continue
            if not isinstance(target, str) or not target.strip():
                raise ValueError("target channel labels must be non-empty strings")
            resolved_source.append(self._source_lookup[key])
            resolved_target.append(target.strip())
        if not resolved_source:
            raise ValueError("channel mapping selects no channels")
        if len(set(resolved_source)) != len(resolved_source):
            raise ValueError("mapping selects a source channel more than once")
        if len(set(resolved_target)) != len(resolved_target):
            raise ValueError("target channel labels must be unique")
        self.mapping = ChannelMapping(tuple(resolved_source), tuple(resolved_target))
        self.output_units = output_units
        if output_units is not None:
            convert_channel_units(np.zeros((1, len(resolved_source))), [output_units] * len(resolved_source), output_units)

    @property
    def target_channels(self) -> tuple[str, ...]:
        return self.mapping.target

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(self.source_channels.index(name) for name in self.mapping.source)

    def resolve(self, requested: str) -> str:
        key = _canonical_label(requested)
        if key not in self._source_lookup:
            raise KeyError(f"unknown source channel: {requested!r}")
        source = self._source_lookup[key]
        try:
            return self.mapping.target[self.mapping.source.index(source)]
        except ValueError as exc:
            raise KeyError(f"channel was dropped: {requested!r}") from exc

    def apply(self, samples: np.ndarray, *, source_units: str | Sequence[str] | None = None) -> np.ndarray:
        values = np.asarray(samples)
        if values.ndim != 2 or values.shape[1] != len(self.source_channels):
            raise ValueError(
                f"samples must have shape (samples, {len(self.source_channels)}), got {values.shape}"
            )
        if values.dtype.kind not in "biuf":
            raise TypeError("samples must contain real numeric values")
        selected = values[:, self.indices]
        if self.output_units is not None:
            if source_units is None:
                raise ValueError("source_units is required when output_units is configured")
            selected = convert_channel_units(selected, source_units, self.output_units)
        return np.array(selected, copy=True)

    def map_chunk(
        self,
        chunk: StreamChunk,
        *,
        source_units: str | Sequence[str] | None = None,
    ) -> StreamChunk:
        if tuple(chunk.channel_names) != tuple(self.source_channels):
            lookup = {_canonical_label(name): index for index, name in enumerate(chunk.channel_names)}
            try:
                indices = tuple(lookup[_canonical_label(name)] for name in self.source_channels)
            except KeyError as exc:
                raise ValueError(f"chunk is missing mapped channel {exc.args[0]!r}") from exc
            reordered = np.asarray(chunk.samples)[:, indices]
            raw = StreamChunk(
                reordered, chunk.sampling_rate, chunk.timestamps,
                self.source_channels, chunk.units, chunk.events, chunk.sequence,
                chunk.metadata,
            )
        else:
            raw = chunk
        source_units = source_units if source_units is not None else raw.units
        mapped = self.apply(raw.samples, source_units=source_units)
        units = self.output_units or raw.units
        return replace(
            raw,
            samples=mapped,
            channel_names=self.target_channels,
            units=units,
            metadata={**dict(raw.metadata), "channel_mapping": True},
        )


def map_channels(
    samples: np.ndarray,
    source_channels: Iterable[str],
    target_channels: Iterable[str] | Mapping[str, str],
) -> np.ndarray:
    """Functional helper for a complete one-to-one channel mapping."""
    return ChannelMapper(source_channels, target_channels).apply(samples)


__all__ = [
    "ChannelInfo", "ChannelMapper", "ChannelMapping", "convert_channel_units",
    "map_channels",
]
