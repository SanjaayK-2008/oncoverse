"""SYNTHETIC, IN-MEMORY STREAM SOURCE FOR TESTING ONLY.

This module must not be used as a clinical, production, or patient data source.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
import copy
import time
from typing import Any

import numpy as np

from ...core.exceptions import DataValidationError
from .contracts import StreamChunk, StreamSource, nonnegative_float, positive_int


class SyntheticStreamSource(StreamSource):
    """Generate finite or endless numeric chunks with reproducible interruptions."""

    synthetic = True

    def __init__(
        self,
        *,
        sample_count: int | None = 64,
        features: int = 2,
        rows_per_chunk: int = 1,
        sample_rate: float = 100.0,
        seed: int = 0,
        start_timestamp: float | None = None,
        interrupt_after: int | None = None,
        max_interruptions: int = 0,
    ):
        self.sample_count = (
            None if sample_count is None else positive_int(sample_count, "sample_count")
        )
        self.features = positive_int(features, "features")
        self.rows_per_chunk = positive_int(rows_per_chunk, "rows_per_chunk")
        self.sample_rate = nonnegative_float(sample_rate, "sample_rate")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be greater than zero")
        self.seed = positive_int(seed, "seed", minimum=0)
        self.start_timestamp = time.time() if start_timestamp is None else nonnegative_float(
            start_timestamp, "start_timestamp"
        )
        self.interrupt_after = (
            None
            if interrupt_after is None
            else positive_int(interrupt_after, "interrupt_after")
        )
        self.max_interruptions = positive_int(
            max_interruptions, "max_interruptions", minimum=0
        )
        self._next_sample = 0
        self._next_chunk_sequence = 0
        self._next_timestamp = self.start_timestamp
        self._attempt = 0
        self._interruptions = 0
        self._closed = False

    @property
    def emitted_samples(self) -> int:
        return self._next_sample

    @property
    def interruptions(self) -> int:
        return self._interruptions

    async def open(self) -> None:
        self._closed = False

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "next_sample": self._next_sample,
            "next_chunk_sequence": self._next_chunk_sequence,
            "next_timestamp": self._next_timestamp,
        }

    def _restore(self, checkpoint: Mapping[str, Any] | None) -> None:
        if checkpoint is None:
            return
        try:
            sample = positive_int(checkpoint["next_sample"], "next_sample", minimum=0)
            sequence = positive_int(
                checkpoint["next_chunk_sequence"], "next_chunk_sequence", minimum=0
            )
            timestamp = nonnegative_float(checkpoint["next_timestamp"], "next_timestamp")
        except (KeyError, TypeError, ValueError) as exc:
            raise DataValidationError("invalid synthetic source checkpoint") from exc
        self._next_sample = sample
        self._next_chunk_sequence = sequence
        self._next_timestamp = timestamp

    async def stream(
        self, checkpoint: Mapping[str, Any] | None = None
    ) -> AsyncIterator[StreamChunk]:
        self._restore(checkpoint)
        self._attempt += 1
        while not self._closed and (
            self.sample_count is None or self._next_sample < self.sample_count
        ):
            remaining = (
                self.sample_count - self._next_sample
                if self.sample_count is not None
                else self.rows_per_chunk
            )
            rows = min(self.rows_per_chunk, remaining)
            start = self._next_sample
            # A per-chunk seed makes replay deterministic without retaining RNG state.
            generator = np.random.default_rng(self.seed + start)
            data = generator.normal(size=(rows, self.features))
            data += np.linspace(0.0, 1.0, self.features)
            data += (start / max(1, self.sample_count or 1)) * 0.1
            duration = rows / self.sample_rate
            self._next_timestamp += duration
            chunk = StreamChunk(
                data=data,
                timestamp=self._next_timestamp,
                sequence=self._next_chunk_sequence,
                sample_count=rows,
                metadata={"synthetic": True, "sample_start": start},
            )
            self._next_sample += rows
            self._next_chunk_sequence += 1
            yield chunk
            if (
                self.interrupt_after is not None
                and self._next_sample >= self.interrupt_after
                and self._attempt <= self.max_interruptions
            ):
                self._interruptions += 1
                raise InterruptedError(
                    f"synthetic source interruption after sample {self._next_sample}"
                )
            if self.sample_rate:
                await asyncio.sleep(duration)

    async def close(self) -> None:
        self._closed = True

    def snapshot(self) -> dict[str, Any]:
        return {
            "synthetic": True,
            "emitted_samples": self.emitted_samples,
            "interruptions": self.interruptions,
            "checkpoint": copy.deepcopy(dict(self.checkpoint())),
        }


__all__ = ["SyntheticStreamSource"]
