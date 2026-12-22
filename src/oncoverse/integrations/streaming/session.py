"""Bounded streaming sessions, prediction history, replay, and lifecycle cleanup."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, replace
import copy
from datetime import datetime, timezone
import threading
import time
from typing import Any
from uuid import uuid4

from .contracts import (
    MemoryReceiver,
    ReplayUnavailableError,
    SessionError,
    StreamReceiver,
    StreamSource,
    invoke_callback,
    nonnegative_float,
    positive_int,
)
from .engine import StreamEngine, StreamEngineConfig
from .inference import StreamingInference
from .monitoring import json_safe


def _iso(value: float | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


class PredictionHistory:
    """Thread-safe sequence-addressed prediction history with hard retention."""

    def __init__(self, limit: int = 1000):
        self.limit = positive_int(limit, "limit")
        self._items: deque[tuple[int, dict[str, Any]]] = deque(maxlen=self.limit)
        self._lock = threading.RLock()
        self._next_sequence = 1
        self._evicted = 0
        self._closed = False
        self._changed = asyncio.Event()

    def append(self, prediction: Any) -> int:
        record = prediction.to_dict() if hasattr(prediction, "to_dict") else json_safe(prediction)
        if not isinstance(record, dict):
            record = {"prediction": record}
        with self._lock:
            sequence = self._next_sequence
            self._next_sequence += 1
            if len(self._items) == self.limit:
                self._evicted += 1
            self._items.append((sequence, copy.deepcopy({**record, "sequence": sequence})))
            self._changed.set()
            return sequence

    def read(
        self, *, after: int | None = None, limit: int | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        maximum = None if limit is None else positive_int(limit, "limit", minimum=0)
        with self._lock:
            info = {
                "retained": len(self._items),
                "oldest_sequence": self._items[0][0] if self._items else None,
                "newest_sequence": self._items[-1][0] if self._items else None,
                "evicted": self._evicted,
                "closed": self._closed,
            }
            if not self._items:
                return [], info
            oldest = self._items[0][0]
            cursor = oldest - 1 if after is None else positive_int(after, "after", minimum=0)
            if cursor < oldest - 1:
                raise ReplayUnavailableError(
                    f"replay cursor {cursor} was evicted; oldest retained sequence is {oldest}"
                )
            selected = [item for item in self._items if item[0] > cursor]
            if maximum is not None:
                selected = selected[:maximum]
            return [copy.deepcopy(record) for _, record in selected], info

    def snapshot(self, limit: int | None = None) -> list[dict[str, Any]]:
        return self.read(limit=limit)[0]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._changed.set()

    async def replay(
        self,
        *,
        after: int | None = None,
        limit: int | None = None,
        follow: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        maximum = None if limit is None else positive_int(limit, "limit", minimum=0)
        emitted = 0
        cursor = after
        while maximum is None or emitted < maximum:
            self._changed.clear()
            records, info = self.read(after=cursor, limit=None if maximum is None else maximum - emitted)
            for record in records:
                yield record
                emitted += 1
                cursor = int(record["sequence"])
                if maximum is not None and emitted >= maximum:
                    return
            if not follow or info["closed"]:
                return
            await self._changed.wait()


class _SessionReceiver(StreamReceiver):
    def __init__(self, downstream: StreamReceiver, history: PredictionHistory):
        self.downstream = downstream
        self.history = history

    async def send(self, output: Any) -> None:
        await self.downstream.send(output)
        self.history.append(output)

    async def flush(self) -> None:
        await invoke_callback(self.downstream.flush)

    async def close(self) -> None:
        try:
            await invoke_callback(self.downstream.close)
        finally:
            self.history.close()


@dataclass(slots=True)
class StreamSession:
    session_id: str
    engine: StreamEngine
    receiver: StreamReceiver
    history: PredictionHistory
    created_at: float
    stopped_at: float | None = None


class StreamSessionManager:
    """Manage independent stream lifecycles suitable for FastAPI lifespan use."""

    def __init__(self, *, max_sessions: int = 32, prediction_history: int = 1000):
        self.max_sessions = positive_int(max_sessions, "max_sessions")
        self.prediction_history = positive_int(prediction_history, "prediction_history")
        self._sessions: dict[str, StreamSession] = {}
        self._lock = threading.RLock()

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(
                session.engine.state.value not in {"stopped", "completed", "failed", "interrupted"}
                for session in self._sessions.values()
            )

    def _session(self, session_id: str) -> StreamSession:
        with self._lock:
            try:
                return self._sessions[session_id]
            except KeyError as exc:
                raise SessionError(f"unknown streaming session: {session_id}") from exc

    def _evict_oldest_terminal(self) -> str | None:
        terminal = [
            session
            for session in self._sessions.values()
            if session.engine.state.value in {"stopped", "completed", "failed", "interrupted"}
        ]
        if not terminal:
            return None
        oldest = min(terminal, key=lambda session: session.stopped_at or session.created_at)
        del self._sessions[oldest.session_id]
        oldest.history.close()
        return oldest.session_id

    async def start(
        self,
        source: StreamSource,
        inference: StreamingInference,
        *,
        receiver: StreamReceiver | None = None,
        config: StreamEngineConfig | Mapping[str, Any] | None = None,
        history_limit: int | None = None,
    ) -> str:
        if not isinstance(inference, StreamingInference):
            raise TypeError("inference must be a StreamingInference instance")
        if config is None:
            options = StreamEngineConfig()
        elif isinstance(config, StreamEngineConfig):
            options = config
        elif isinstance(config, Mapping):
            options = StreamEngineConfig(**dict(config))
        else:
            raise TypeError("config must be StreamEngineConfig, a mapping, or None")
        session_id = uuid4().hex
        retention = self.prediction_history if history_limit is None else positive_int(
            history_limit, "history_limit"
        )
        history = PredictionHistory(retention)
        downstream = receiver or MemoryReceiver(retention)
        session_receiver = _SessionReceiver(downstream, history)
        engine = StreamEngine(
            source,
            session_receiver,
            validator=inference.validator,
            buffer=inference.buffer,
            preprocessor=inference.preprocessor,
            inference=inference,
            config=replace(options, session_id=session_id),
            device=inference.device,
        )
        session = StreamSession(
            session_id=session_id,
            engine=engine,
            receiver=downstream,
            history=history,
            created_at=time.time(),
        )
        with self._lock:
            while len(self._sessions) >= self.max_sessions:
                if self._evict_oldest_terminal() is None:
                    raise SessionError(
                        f"maximum active streaming sessions reached: {self.max_sessions}"
                    )
            self._sessions[session_id] = session
        try:
            await engine.start()
        except Exception:
            with self._lock:
                self._sessions.pop(session_id, None)
            history.close()
            raise
        return session_id

    async def create(self, *args: Any, **kwargs: Any) -> str:
        return await self.start(*args, **kwargs)

    async def wait(self, session_id: str) -> dict[str, Any]:
        session = self._session(session_id)
        try:
            return await session.engine.wait()
        finally:
            if session.engine.state.value in {"stopped", "completed", "failed", "interrupted"}:
                with self._lock:
                    session.stopped_at = session.stopped_at or time.time()

    async def stop(self, session_id: str, timeout: float | None = None) -> dict[str, Any]:
        session = self._session(session_id)
        try:
            return await session.engine.stop(timeout)
        finally:
            if session.engine.state.value in {"stopped", "completed", "failed", "interrupted"}:
                with self._lock:
                    session.stopped_at = session.stopped_at or time.time()

    def status(self, session_id: str) -> dict[str, Any]:
        session = self._session(session_id)
        status = session.engine.status()
        _, retention = session.history.read(limit=0)
        status.update(
            {
                "created_at": _iso(session.created_at),
                "stopped_at": _iso(session.stopped_at),
                "retention": retention,
            }
        )
        return status

    def statistics(self, session_id: str) -> dict[str, Any]:
        status = self.status(session_id)
        return {
            "session_id": session_id,
            "state": status["state"],
            "metrics": {
                key: value
                for key, value in status.items()
                if key
                not in {
                    "session_id", "state", "error", "created_at", "stopped_at",
                    "retention", "synthetic_source", "source_completed", "queue_policy",
                }
            },
            "retention": status["retention"],
            "error": status["error"],
        }

    async def predictions(
        self,
        session_id: str,
        *,
        limit: int | None = 100,
        after: int | None = None,
    ) -> list[dict[str, Any]]:
        session = self._session(session_id)
        if after is None:
            return session.history.snapshot(limit=limit)
        return session.history.read(after=after, limit=limit)[0]

    async def replay(
        self,
        session_id: str,
        *,
        after: int | None = None,
        limit: int | None = None,
        follow: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        session = self._session(session_id)
        async for record in session.history.replay(
            after=after, limit=limit, follow=follow
        ):
            yield record

    def cleanup(self, *, max_idle_seconds: float | None = None) -> list[str]:
        idle = (
            None
            if max_idle_seconds is None
            else nonnegative_float(max_idle_seconds, "max_idle_seconds")
        )
        # Keep cleanup explicit: only terminal sessions are eligible.
        now = time.time()
        removed: list[str] = []
        with self._lock:
            for session_id, session in list(self._sessions.items()):
                if session.engine.state.value not in {"stopped", "completed", "failed", "interrupted"}:
                    continue
                stopped = session.stopped_at or session.created_at
                if idle is None or now - stopped >= idle:
                    del self._sessions[session_id]
                    session.history.close()
                    removed.append(session_id)
        return removed

    async def shutdown(self) -> dict[str, Any]:
        with self._lock:
            session_ids = list(self._sessions)
        results = await asyncio.gather(
            *(self.stop(session_id) for session_id in session_ids),
            return_exceptions=True,
        )
        report: dict[str, Any] = {}
        for session_id, result in zip(session_ids, results):
            if isinstance(result, BaseException):
                report[session_id] = {
                    "error": f"{type(result).__name__}: {result}",
                    "status": self.status(session_id) if session_id in self._sessions else None,
                }
            else:
                report[session_id] = result
        with self._lock:
            self._sessions.clear()
        return report

    async def close(self) -> dict[str, Any]:
        return await self.shutdown()

    async def __aenter__(self) -> "StreamSessionManager":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.shutdown()


__all__ = ["PredictionHistory", "StreamSession", "StreamSessionManager"]
