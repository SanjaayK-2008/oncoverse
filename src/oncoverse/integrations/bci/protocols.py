"""Non-actuating experimental protocols and timestamped trial scheduling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from numbers import Integral
import threading
import time
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from .base import BCIEvent, BaseBCIDevice, EventType
from .events import EventBus
from .exceptions import BCIProtocolError


class BCIProtocol(ABC):
    """A schedule of passive recording events; never controls physical actuators."""

    name = "bci"

    @abstractmethod
    def events(self, *, start_time: float, session_id: str | int) -> Iterator[BCIEvent]:
        """Yield events in chronological order."""


@dataclass(frozen=True)
class TrialSpec:
    code: int | str
    label: str
    duration: float
    cue: str | None = None


class TrialProtocol(BCIProtocol):
    """Configurable repeated trials with cue/rest intervals and marker events."""

    name = "trials"

    def __init__(
        self,
        trials: Iterable[TrialSpec],
        *,
        repetitions: int = 1,
        inter_trial_interval: float = 1.0,
        preparation: float = 0.0,
        completion: float = 0.0,
        session_code: int | str = "session",
        session_label: str = "recording session",
        randomize: bool = False,
        seed: int | None = None,
    ) -> None:
        specs = tuple(trials)
        if not specs or any(not isinstance(trial, TrialSpec) for trial in specs):
            raise BCIProtocolError("trials must contain TrialSpec values")
        for trial in specs:
            if not trial.label or not isinstance(trial.duration, (int, float)) or not math.isfinite(trial.duration) or trial.duration <= 0:
                raise BCIProtocolError("trial labels and positive finite durations are required")
        for name, value in (
            ("repetitions", repetitions),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise BCIProtocolError(f"{name} must be a positive integer")
        for name, value in (
            ("inter_trial_interval", inter_trial_interval),
            ("preparation", preparation),
            ("completion", completion),
        ):
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise BCIProtocolError(f"{name} must be a non-negative finite number")
        if randomize and seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral)):
            raise BCIProtocolError("seed must be an integer when randomize=True")
        self.trials = specs
        self.repetitions = int(repetitions)
        self.inter_trial_interval = float(inter_trial_interval)
        self.preparation = float(preparation)
        self.completion = float(completion)
        self.session_code = session_code
        self.session_label = session_label
        self.randomize = randomize
        self.seed = seed

    @property
    def duration(self) -> float:
        return (
            self.preparation
            + self.repetitions * sum(trial.duration + self.inter_trial_interval for trial in self.trials)
            + self.completion
        )

    def events(self, *, start_time: float, session_id: str | int) -> Iterator[BCIEvent]:
        if not isinstance(start_time, (int, float)) or not math.isfinite(start_time):
            raise BCIProtocolError("start_time must be finite")
        yield BCIEvent(
            start_time, self.session_code, EventType.SESSION,
            label=self.session_label, session_id=session_id,
        )
        schedule = list(self.trials) * self.repetitions
        if self.randomize:
            rng = np.random.default_rng(self.seed)
            indices = rng.permutation(len(schedule))
            schedule = [schedule[int(index)] for index in indices]
        cursor = start_time + self.preparation
        for trial_id, trial in enumerate(schedule, start=1):
            yield BCIEvent(
                cursor, trial.code, EventType.TRIAL,
                label=f"trial {trial_id}: {trial.label}", trial_id=trial_id,
                session_id=session_id,
            )
            yield BCIEvent(
                cursor, trial.cue or trial.code, EventType.STIMULUS,
                label=trial.cue or trial.label, trial_id=trial_id,
                session_id=session_id, value={"simulated_marker_only": True},
            )
            cursor += trial.duration
            yield BCIEvent(
                cursor, "trial_end", EventType.MARKER,
                label=f"end {trial.label}", trial_id=trial_id,
                session_id=session_id,
            )
            cursor += self.inter_trial_interval
        yield BCIEvent(
            cursor + self.completion, "session_end", EventType.SESSION,
            label="recording session complete", session_id=session_id,
        )


class RestingProtocol(TrialProtocol):
    name = "resting"

    def __init__(self, duration: float, *, code: int | str = "rest", **kwargs: Any) -> None:
        super().__init__([TrialSpec(code, "resting", duration)], repetitions=1, inter_trial_interval=0.0, **kwargs)


class ERPProtocol(TrialProtocol):
    name = "erp"

    def __init__(
        self,
        *,
        n_trials: int = 20,
        duration: float = 2.0,
        target_code: int | str = "target",
        non_target_code: int | str = "non-target",
        **kwargs: Any,
    ) -> None:
        if isinstance(n_trials, bool) or not isinstance(n_trials, Integral) or n_trials < 1:
            raise BCIProtocolError("n_trials must be a positive integer")
        schedule = [
            TrialSpec(target_code, "target", duration) if index % 2 == 0 else TrialSpec(non_target_code, "non-target", duration)
            for index in range(int(n_trials))
        ]
        super().__init__(schedule, repetitions=1, **kwargs)


class SSVEPProtocol(TrialProtocol):
    name = "ssvep"

    def __init__(
        self,
        frequencies: Iterable[float],
        *,
        duration: float = 4.0,
        repetitions: int = 10,
        **kwargs: Any,
    ) -> None:
        values = tuple(frequencies)
        if not values or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in values):
            raise BCIProtocolError("frequencies must contain positive finite values")
        super().__init__(
            [TrialSpec(f"ssvep:{value:g}", f"SSVEP {value:g} Hz", duration, cue=f"{value:g}Hz") for value in values],
            repetitions=repetitions, **kwargs,
        )


class MotorImageryProtocol(TrialProtocol):
    name = "motor_imagery"

    def __init__(
        self,
        classes: Iterable[str] = ("left_hand", "right_hand"),
        *,
        duration: float = 4.0,
        repetitions: int = 10,
        **kwargs: Any,
    ) -> None:
        values = tuple(classes)
        if not values:
            raise BCIProtocolError("classes must not be empty")
        super().__init__(
            [TrialSpec(value, value.replace("_", " "), duration) for value in values],
            repetitions=repetitions, **kwargs,
        )


class ProtocolRunner:
    """Run a passive event schedule and optionally forward markers to a device."""

    def __init__(
        self,
        protocol: BCIProtocol,
        event_bus: EventBus | None = None,
        *,
        device: BaseBCIDevice | None = None,
        session_id: str | int = "session",
        timestamp_clock: Callable[[], float] = time.time,
        max_emitted: int = 10_000,
    ) -> None:
        if not isinstance(protocol, BCIProtocol):
            raise TypeError("protocol must be a BCIProtocol")
        if not callable(timestamp_clock):
            raise TypeError("timestamp_clock must be callable")
        if isinstance(max_emitted, bool) or not isinstance(max_emitted, Integral) or max_emitted < 1:
            raise ValueError("max_emitted must be a positive integer")
        self.protocol = protocol
        self.event_bus = EventBus() if event_bus is None else event_bus
        self.device = device
        self.session_id = session_id
        self.timestamp_clock = timestamp_clock
        self.max_emitted = int(max_emitted)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.emitted: list[BCIEvent] = []

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, *, background: bool = True) -> "ProtocolRunner":
        if self.running:
            return self
        self._stop.clear()
        self.emitted.clear()
        self.error = None
        if background:
            self._thread = threading.Thread(target=self._thread_target, name="bci-protocol", daemon=True)
            self._thread.start()
        else:
            self._run()
        return self

    def _thread_target(self) -> None:
        try:
            self._run()
        except BaseException as exc:
            self.error = exc

    def _run(self) -> None:
        started = self.timestamp_clock()
        for event in self.protocol.events(start_time=started, session_id=self.session_id):
            delay = event.timestamp - self.timestamp_clock()
            if delay > 0 and self._stop.wait(delay):
                return
            if self._stop.is_set():
                return
            self.event_bus.emit(event)
            if self.device is not None:
                self.device.marker(event)
            self.emitted.append(event)
            if len(self.emitted) > self.max_emitted:
                del self.emitted[:-self.max_emitted]

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def __enter__(self) -> "ProtocolRunner":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.stop()


@dataclass(frozen=True)
class EpochBatch:
    samples: np.ndarray
    timestamps: np.ndarray
    events: tuple[BCIEvent, ...]
    sampling_rate: float

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(str(event.label or event.code) for event in self.events)


def extract_epochs(
    samples: np.ndarray,
    timestamps: np.ndarray,
    events: Iterable[BCIEvent],
    sampling_rate: float,
    *,
    tmin: float = -0.2,
    tmax: float = 0.8,
) -> EpochBatch:
    """Slice event-locked epochs, skipping events without full temporal support."""
    values = np.asarray(samples)
    times = np.asarray(timestamps, dtype=np.float64)
    if values.ndim != 2 or times.ndim != 1 or len(times) != values.shape[0]:
        raise ValueError("samples and timestamps must align as (time, channels)")
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("timestamps must be finite and non-decreasing")
    if not isinstance(sampling_rate, (int, float)) or not math.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive")
    if tmin >= tmax:
        raise ValueError("tmin must be less than tmax")
    offset = int(math.ceil(-tmin * sampling_rate))
    count = int(math.floor((tmax - tmin) * sampling_rate)) + 1
    selected, selected_events = [], []
    for event in events:
        center = int(np.searchsorted(times, event.timestamp))
        if center >= len(times):
            center = len(times) - 1
        elif center > 0 and abs(times[center - 1] - event.timestamp) <= abs(times[center] - event.timestamp):
            center -= 1
        start = center - offset
        stop = start + count
        if start < 0 or stop > len(values):
            continue
        selected.append(values[start:stop])
        synchronized = BCIEvent(
            timestamp=float(times[center]), code=event.code, event_type=event.event_type,
            label=event.label, trial_id=event.trial_id, session_id=event.session_id,
            value=event.value, sample_index=offset, metadata=event.metadata,
        )
        selected_events.append(synchronized)
    if not selected:
        return EpochBatch(np.empty((0, count, values.shape[1])), np.arange(count) / sampling_rate, (), float(sampling_rate))
    return EpochBatch(
        np.stack(selected), np.arange(count) / sampling_rate, tuple(selected_events), float(sampling_rate),
    )


__all__ = [
    "BCIProtocol", "EpochBatch", "ERPProtocol", "MotorImageryProtocol",
    "ProtocolRunner", "RestingProtocol", "SSVEPProtocol", "TrialProtocol",
    "TrialSpec", "extract_epochs",
]
