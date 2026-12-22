"""Cancellation-safe bounded asynchronous stream pipeline engine."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import inspect
import time
from typing import Any

from ...core.exceptions import DataValidationError
from .contracts import (
    Callback,
    MemoryReceiver,
    SequenceDropDetector,
    SessionError,
    StreamBackpressureError,
    StreamChunk,
    StreamProcessingError,
    StreamReceiver,
    StreamSource,
    StreamState,
    StreamValidator,
    StreamingError,
    invoke_callback,
    nonnegative_float,
    positive_int,
)
from .monitoring import StreamMetrics
from .windows import Window

_END = object()
_ABORT = object()


@dataclass(frozen=True, slots=True)
class StreamEngineConfig:
    """Bounds and recovery policy for every pipeline stage."""

    input_queue_size: int = 64
    validated_queue_size: int = 64
    buffered_queue_size: int = 32
    prepared_queue_size: int = 32
    output_queue_size: int = 64
    output_history_size: int = 1000
    queue_policy: str = "block"
    max_retries: int = 3
    retry_delay: float = 0.1
    retry_backoff: float = 2.0
    max_retry_delay: float = 30.0
    retry_on: tuple[type[Exception], ...] = (
        ConnectionError,
        TimeoutError,
        InterruptedError,
        OSError,
    )
    stop_timeout: float = 10.0
    session_id: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "input_queue_size",
            "validated_queue_size",
            "buffered_queue_size",
            "prepared_queue_size",
            "output_queue_size",
            "output_history_size",
        ):
            object.__setattr__(self, name, positive_int(getattr(self, name), name))
        object.__setattr__(
            self, "max_retries", positive_int(self.max_retries, "max_retries", minimum=0)
        )
        object.__setattr__(
            self, "retry_delay", nonnegative_float(self.retry_delay, "retry_delay")
        )
        object.__setattr__(
            self,
            "retry_backoff",
            nonnegative_float(self.retry_backoff, "retry_backoff"),
        )
        if self.retry_backoff < 1:
            raise ValueError("retry_backoff must be at least 1")
        object.__setattr__(
            self,
            "max_retry_delay",
            nonnegative_float(self.max_retry_delay, "max_retry_delay"),
        )
        object.__setattr__(
            self, "stop_timeout", nonnegative_float(self.stop_timeout, "stop_timeout")
        )
        if self.queue_policy not in {"block", "drop_oldest", "reject"}:
            raise ValueError("queue_policy must be 'block', 'drop_oldest', or 'reject'")
        if not self.retry_on or any(
            not isinstance(item, type) or not issubclass(item, Exception)
            for item in self.retry_on
        ):
            raise ValueError("retry_on must contain Exception subclasses, not BaseException")
        object.__setattr__(self, "retry_on", tuple(self.retry_on))


class StreamDataValidator(StreamValidator):
    """Validate chunk envelopes, bounds, and optional ordered sequence numbers."""

    def __init__(
        self,
        *,
        max_chunk_samples: int = 4096,
        check_sequence: bool = True,
        expected_sequence: int | None = 0,
        allow_out_of_order: bool = False,
    ):
        self.max_chunk_samples = positive_int(
            max_chunk_samples, "max_chunk_samples"
        )
        self.sequence = SequenceDropDetector(
            expected_sequence=expected_sequence if check_sequence else None,
            allow_out_of_order=allow_out_of_order,
        )

    @property
    def dropped(self) -> int:
        return self.sequence.dropped + self.sequence.duplicates

    async def validate(self, chunk: StreamChunk) -> StreamChunk | None:
        if not isinstance(chunk, StreamChunk):
            raise DataValidationError("sources must yield StreamChunk objects")
        size = chunk.size
        if size <= 0:
            raise DataValidationError("stream chunks must contain at least one sample")
        if size > self.max_chunk_samples:
            raise DataValidationError(
                f"chunk contains {size} samples; limit is {self.max_chunk_samples}"
            )
        if chunk.data is None:
            raise DataValidationError("stream chunk data must not be None")
        if not self.sequence.observe(chunk):
            return None
        return chunk


def _identity(value: Any) -> Any:
    return value


def _item_size(item: Any) -> int:
    if isinstance(item, StreamChunk):
        return item.size
    if isinstance(item, Window):
        return item.size
    return 1


def _outputs(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


class StreamEngine:
    """Run ingestion, validation, buffering, preprocessing, inference, and sink.

    Each stage has its own bounded queue and task. Blocking is the default
    backpressure policy; dropping or rejecting overflow is always reflected in
    metrics. Source transport errors alone are eligible for reconnection.
    """

    def __init__(
        self,
        source: StreamSource,
        receiver: StreamReceiver | None = None,
        *,
        validator: Callable[[StreamChunk], Any] | StreamValidator | None = None,
        buffer: Callable[[StreamChunk], Any] | None = None,
        preprocessor: Callable[[Any], Any] | None = None,
        inference: Callable[[Any], Any] | None = None,
        config: StreamEngineConfig | None = None,
        device: str = "cpu",
    ):
        if not isinstance(source, StreamSource):
            raise TypeError("source must implement StreamSource")
        if inference is None:
            raise TypeError("inference callback is required")
        self.source = source
        self.config = config or StreamEngineConfig()
        self.receiver = receiver or MemoryReceiver(self.config.output_history_size)
        self.validator = validator or StreamDataValidator()
        self._validator_callback = (
            self.validator.validate
            if isinstance(self.validator, StreamValidator)
            else self.validator
        )
        self.buffer = buffer or _identity
        self.preprocessor = preprocessor or _identity
        self.inference = inference
        self.metrics = StreamMetrics(device=device)
        self._queues: dict[str, asyncio.Queue[Any]] = {}
        self._tasks: list[asyncio.Task[Any]] = []
        self._supervisor: asyncio.Task[dict[str, Any]] | None = None
        self._ingestion_task: asyncio.Task[Any] | None = None
        self._stop_event = asyncio.Event()
        self._abort_event = asyncio.Event()
        self._state = StreamState.CREATED
        self._failure: StreamingError | None = None
        self._failure_stage: str | None = None
        self._validator_drops = 0
        self._buffer_drops = 0
        self._source_completed = False

    @property
    def state(self) -> StreamState:
        return self._state

    @property
    def queues(self) -> dict[str, asyncio.Queue[Any]]:
        return dict(self._queues)

    def _queue_sizes(self) -> dict[str, int]:
        return {name: queue.qsize() for name, queue in self._queues.items()}

    def _set_state(self, state: StreamState) -> None:
        self._state = state
        self.metrics.set_state(state)

    def _set_failure(
        self,
        error: StreamingError,
        stage: str,
        original: BaseException | None = None,
        *,
        record: bool = True,
    ) -> None:
        if self._failure is None:
            self._failure = error
            self._failure_stage = stage
        if record:
            self.metrics.record_error(original or error, stage)
        self._set_state(StreamState.FAILED)
        self._abort_event.set()

    async def _receive(self, queue: asyncio.Queue[Any]) -> Any:
        if not queue.empty():
            return queue.get_nowait()
        get_task = asyncio.create_task(queue.get())
        abort_task = asyncio.create_task(self._abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {get_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if get_task in done:
                return get_task.result()
            get_task.cancel()
            await asyncio.gather(get_task, return_exceptions=True)
            return _ABORT
        finally:
            abort_task.cancel()
            await asyncio.gather(abort_task, return_exceptions=True)

    async def _put(
        self, queue: asyncio.Queue[Any], item: Any, stage: str, *, force: bool = False
    ) -> bool:
        if not force and self._abort_event.is_set():
            return False
        if force and self._abort_event.is_set():
            return False
        if not queue.full():
            queue.put_nowait(item)
            return True
        if not force and self.config.queue_policy == "drop_oldest":
            dropped = queue.get_nowait()
            queue.task_done()
            self.metrics.record_drop(f"queue_{stage}", _item_size(dropped))
            queue.put_nowait(item)
            return True
        if not force and self.config.queue_policy == "reject":
            raise StreamBackpressureError(f"{stage} queue is full")
        put_task = asyncio.create_task(queue.put(item))
        abort_task = asyncio.create_task(self._abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {put_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if put_task in done:
                put_task.result()
                return True
            put_task.cancel()
            await asyncio.gather(put_task, return_exceptions=True)
            return False
        finally:
            abort_task.cancel()
            await asyncio.gather(abort_task, return_exceptions=True)

    def _sync_drops(self) -> None:
        validator_drops = int(getattr(self.validator, "dropped", 0))
        if validator_drops > self._validator_drops:
            self.metrics.record_drop(
                "sequence_validation", validator_drops - self._validator_drops
            )
            self._validator_drops = validator_drops
        buffer_drops = int(getattr(self.buffer, "dropped", 0))
        if buffer_drops > self._buffer_drops:
            self.metrics.record_drop("windowing", buffer_drops - self._buffer_drops)
            self._buffer_drops = buffer_drops

    async def _stage_worker(
        self,
        name: str,
        input_queue: asyncio.Queue[Any],
        output_queue: asyncio.Queue[Any] | None,
        callback: Callable[..., Any],
    ) -> None:
        try:
            while not self._abort_event.is_set():
                item = await self._receive(input_queue)
                if item is _ABORT:
                    return
                try:
                    if item is _END:
                        flush = getattr(callback, "flush", None)
                        if callable(flush):
                            flush_started = time.perf_counter()
                            flushed = _outputs(await invoke_callback(flush))
                            self.metrics.record_processing(
                                time.perf_counter() - flush_started
                            )
                            if name == "buffer":
                                self.metrics.record_window(
                                    sum(isinstance(output, Window) for output in flushed)
                                )
                            for output in flushed:
                                if output_queue is None or not await self._put(
                                    output_queue, output, name
                                ):
                                    return
                        if output_queue is not None:
                            if not await self._put(output_queue, _END, name, force=True):
                                return
                        self._sync_drops()
                        return
                    started = time.perf_counter()
                    result = await invoke_callback(callback, item)
                    elapsed = time.perf_counter() - started
                    if name == "inference":
                        self.metrics.record_inference(elapsed)
                    else:
                        self.metrics.record_processing(elapsed)
                    outputs = _outputs(result)
                    if name == "validation":
                        for output in outputs:
                            if isinstance(output, StreamChunk):
                                self.metrics.record_processed(output.size)
                    elif name == "buffer":
                        self.metrics.record_window(
                            sum(isinstance(output, Window) for output in outputs)
                        )
                    elif name == "inference":
                        self.metrics.record_prediction(len(outputs))
                    self._sync_drops()
                    for output in outputs:
                        if output_queue is None or not await self._put(
                            output_queue, output, name
                        ):
                            return
                finally:
                    input_queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            wrapped = StreamProcessingError(f"{name} stage failed: {exc}")
            self._set_failure(wrapped, name, exc)
            raise wrapped from exc

    async def _sink_worker(self, output_queue: asyncio.Queue[Any]) -> None:
        try:
            while not self._abort_event.is_set():
                item = await self._receive(output_queue)
                if item is _ABORT:
                    return
                try:
                    if item is _END:
                        await invoke_callback(self.receiver.flush)
                        await invoke_callback(self.receiver.close)
                        return
                    started = time.perf_counter()
                    await invoke_callback(self.receiver.send, item)
                    self.metrics.record_processing(time.perf_counter() - started)
                finally:
                    output_queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            wrapped = StreamProcessingError(f"output sink failed: {exc}")
            self._set_failure(wrapped, "sink", exc)
            raise wrapped from exc

    async def _close_iterator(self, iterator: Any) -> None:
        close = getattr(iterator, "aclose", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result

    async def _retry_sleep(self, delay: float) -> bool:
        if delay <= 0:
            await asyncio.sleep(0)
            return not self._abort_event.is_set()
        sleep_task = asyncio.create_task(asyncio.sleep(delay))
        abort_task = asyncio.create_task(self._abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {sleep_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
            )
            return sleep_task in done and not self._abort_event.is_set()
        finally:
            sleep_task.cancel()
            abort_task.cancel()
            await asyncio.gather(sleep_task, abort_task, return_exceptions=True)

    async def _ingest(self, raw_queue: asyncio.Queue[Any]) -> None:
        checkpoint: Mapping[str, Any] | None = None
        retries = 0
        iterator: AsyncIterator[StreamChunk] | None = None
        try:
            while not self._abort_event.is_set() and not self._stop_event.is_set():
                try:
                    await invoke_callback(self.source.open)
                    self._set_state(
                        StreamState.RECONNECTING if retries else StreamState.RUNNING
                    )
                    iterator = self.source.stream(checkpoint)
                    async for chunk in iterator:
                        if self._stop_event.is_set() or self._abort_event.is_set():
                            break
                        self.metrics.record_received(chunk.size)
                        if not await self._put(raw_queue, chunk, "input"):
                            break
                    else:
                        if not self._stop_event.is_set():
                            self._source_completed = True
                            break
                    if self._stop_event.is_set():
                        break
                except asyncio.CancelledError:
                    if self._stop_event.is_set() and not self._abort_event.is_set():
                        break
                    raise
                except self.config.retry_on as exc:
                    self.metrics.record_error(exc, "source")
                    self.metrics.record_interruption()
                    if retries >= self.config.max_retries:
                        error = StreamProcessingError(
                            f"source retries exhausted after {retries} reconnect(s): {exc}"
                        )
                        self._set_failure(error, "source", record=False)
                        return
                    checkpoint = dict(self.source.checkpoint())
                    retries += 1
                    delay = min(
                        self.config.retry_delay
                        * (self.config.retry_backoff ** (retries - 1)),
                        self.config.max_retry_delay,
                    )
                    self.metrics.record_retry(retries, delay)
                    self._set_state(StreamState.RECONNECTING)
                    await self._close_iterator(iterator)
                    iterator = None
                    if not await self._retry_sleep(delay):
                        return
                except Exception as exc:
                    raise StreamProcessingError(f"source ingestion failed: {exc}") from exc
                finally:
                    if iterator is not None:
                        await self._close_iterator(iterator)
                        iterator = None
        finally:
            await invoke_callback(self.source.close)
            if not self._abort_event.is_set():
                await self._put(raw_queue, _END, "input", force=True)

    async def _supervise(self) -> dict[str, Any]:
        self._queues = {
            "input": asyncio.Queue(maxsize=self.config.input_queue_size),
            "validated": asyncio.Queue(maxsize=self.config.validated_queue_size),
            "buffered": asyncio.Queue(maxsize=self.config.buffered_queue_size),
            "prepared": asyncio.Queue(maxsize=self.config.prepared_queue_size),
            "output": asyncio.Queue(maxsize=self.config.output_queue_size),
        }
        self.metrics.start(self.metrics.snapshot()["device"])
        self._set_state(StreamState.RUNNING)
        self._ingestion_task = asyncio.create_task(
            self._ingest(self._queues["input"]), name=f"{self.config.session_id or 'stream'}-ingest"
        )
        self._tasks = [
            self._ingestion_task,
            asyncio.create_task(
                self._stage_worker(
                    "validation", self._queues["input"], self._queues["validated"], self._validator_callback
                ),
                name=f"{self.config.session_id or 'stream'}-validate",
            ),
            asyncio.create_task(
                self._stage_worker(
                    "buffer", self._queues["validated"], self._queues["buffered"], self.buffer
                ),
                name=f"{self.config.session_id or 'stream'}-buffer",
            ),
            asyncio.create_task(
                self._stage_worker(
                    "preprocessing", self._queues["buffered"], self._queues["prepared"], self.preprocessor
                ),
                name=f"{self.config.session_id or 'stream'}-preprocess",
            ),
            asyncio.create_task(
                self._stage_worker(
                    "inference", self._queues["prepared"], self._queues["output"], self.inference
                ),
                name=f"{self.config.session_id or 'stream'}-inference",
            ),
            asyncio.create_task(
                self._sink_worker(self._queues["output"]),
                name=f"{self.config.session_id or 'stream'}-sink",
            ),
        ]
        try:
            results = await asyncio.gather(*self._tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception) and self._failure is None:
                    self._set_failure(
                        StreamProcessingError(f"pipeline task failed: {result}"),
                        "supervisor",
                        result,
                    )
            if self._failure is not None:
                raise self._failure
            if self._stop_event.is_set() and not self._source_completed:
                self._set_state(StreamState.STOPPED)
            else:
                self._set_state(StreamState.COMPLETED)
        except asyncio.CancelledError:
            self.metrics.record_interruption()
            self._set_state(StreamState.INTERRUPTED)
            raise
        finally:
            self.metrics.finish()
            for task in self._tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
        return self.status()

    async def start(self) -> "StreamEngine":
        if self._supervisor is not None:
            raise StreamingError("stream engine has already been started")
        if self._stop_event.is_set():
            raise StreamingError("a stopped stream engine cannot be restarted; create a new engine")
        self._supervisor = asyncio.create_task(
            self._supervise(), name=f"{self.config.session_id or 'stream'}-runner"
        )
        return self

    async def wait(self) -> dict[str, Any]:
        if self._supervisor is None:
            raise StreamingError("stream engine has not been started")
        return await self._supervisor

    async def run(self) -> dict[str, Any]:
        await self.start()
        return await self.wait()

    async def stop(self, timeout: float | None = None) -> dict[str, Any]:
        if self._supervisor is None:
            self._set_state(StreamState.STOPPED)
            self.metrics.finish()
            return self.status()
        if self._supervisor.done():
            return self.status()
        self._stop_event.set()
        self._set_state(StreamState.STOPPING)
        if self._ingestion_task is not None and not self._ingestion_task.done():
            self._ingestion_task.cancel()
        grace = self.config.stop_timeout if timeout is None else nonnegative_float(timeout, "timeout")
        try:
            await asyncio.wait_for(asyncio.shield(self._supervisor), timeout=grace)
        except asyncio.TimeoutError as exc:
            self._supervisor.cancel()
            await asyncio.gather(self._supervisor, return_exceptions=True)
            self._set_state(StreamState.INTERRUPTED)
            raise StreamingError(
                f"stream did not stop within {grace} seconds; tasks were cancelled"
            ) from exc
        return self.status()

    def status(self) -> dict[str, Any]:
        error = None
        if self._failure is not None:
            error = {
                "type": type(self._failure).__name__,
                "stage": self._failure_stage,
                "detail": str(self._failure),
                "cause": type(self._failure.__cause__).__name__ if self._failure.__cause__ else None,
            }
        snapshot = self.metrics.snapshot(self._queue_sizes())
        snapshot.update(
            {
                "session_id": self.config.session_id,
                "synthetic_source": bool(getattr(self.source, "synthetic", False)),
                "source_completed": self._source_completed,
                "error": error,
                "queue_policy": self.config.queue_policy,
            }
        )
        return snapshot

    def predictions(self, limit: int | None = None) -> list[Any]:
        snapshot = getattr(self.receiver, "snapshot", None)
        return snapshot(limit) if callable(snapshot) else []

    async def close(self, timeout: float | None = None) -> dict[str, Any]:
        return await self.stop(timeout)


__all__ = [
    "StreamDataValidator", "StreamEngine", "StreamEngineConfig",
]
