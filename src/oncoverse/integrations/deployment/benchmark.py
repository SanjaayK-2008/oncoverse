from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
import time
from typing import Any, Iterable

import numpy as np

from ...utils.device import get_memory_info
from .registry import DeploymentRuntime
from .runtime import prepare_input


try:
    import psutil
except ImportError:  # pragma: no cover - depends on host
    psutil = None

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _maxrss_bytes() -> int | None:
    if resource is None:
        return None
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys_platform() == "darwin":
        return int(value)
    return int(value * 1024)


def sys_platform() -> str:
    import sys

    return sys.platform


def current_rss_bytes() -> int | None:
    if psutil is None:
        return None
    try:
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except (psutil.Error, OSError):
        return None


def resource_snapshot() -> dict[str, Any]:
    cuda: dict[str, Any] = {}
    try:
        import torch
        if torch.cuda.is_available():
            cuda = {
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
                "process_lifetime_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "note": "CUDA allocated/reserved are snapshots; peak is process-lifetime, not per benchmark.",
            }
    except (ImportError, RuntimeError):
        pass
    rss = current_rss_bytes()
    snapshot: dict[str, Any] = {
        "process_rss_bytes": rss,
        "process_lifetime_max_rss_bytes": _maxrss_bytes(),
        "cuda": cuda or None,
        "memory_measurement_available": rss is not None,
    }
    return snapshot


@dataclass
class BatchTrial:
    requested_batch_size: int
    evaluated_batch_size: int
    repeats: int
    latency_ms_median: float
    latency_ms_p95: float
    latency_ms_min: float
    latency_ms_max: float
    samples_per_second: float
    cpu_seconds: float
    process_rss_before_bytes: int | None
    process_rss_after_bytes: int | None
    process_rss_peak_bytes: int | None
    input_tensor_bytes: int
    memory_ok: bool | None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BatchOptimization:
    selected_batch_size: int | None
    status: str
    trials: list[BatchTrial] = field(default_factory=list)
    resources: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.selected_batch_size is not None and self.status != "latency_only_memory_unverified"

    def as_dict(self) -> dict[str, Any]:
        return {
            "selected_batch_size": self.selected_batch_size,
            "status": self.status,
            "passed": self.passed,
            "trials": [trial.as_dict() for trial in self.trials],
            "resources": self.resources,
            "limitations": self.limitations,
        }


class BatchSizeOptimizer:
    """Benchmark isolated batches with optional RSS and input-size budgets.

    Each candidate is timed on one batch, making it suitable for low-memory
    exploration. The result is host-specific and does not guarantee target-edge
    latency or memory behavior.
    """

    def __init__(
        self,
        runtime: DeploymentRuntime,
        *,
        batch_sizes: Iterable[int] = (1, 2, 4, 8),
        repeats: int = 5,
        warmup: int = 1,
        memory_limit_bytes: int | None = None,
        max_batch_elements: int | None = None,
    ) -> None:
        if not isinstance(runtime, DeploymentRuntime):
            raise TypeError("runtime must implement DeploymentRuntime")
        self.runtime = runtime
        sizes = tuple(_positive_int(item, "batch_sizes entry") for item in batch_sizes)
        if not sizes:
            raise ValueError("batch_sizes must not be empty")
        self.batch_sizes = tuple(dict.fromkeys(sizes))
        self.repeats = _positive_int(repeats, "repeats")
        self.warmup = _positive_int(warmup, "warmup", minimum=0)
        if memory_limit_bytes is not None:
            memory_limit_bytes = _positive_int(memory_limit_bytes, "memory_limit_bytes")
        if max_batch_elements is not None:
            max_batch_elements = _positive_int(max_batch_elements, "max_batch_elements")
        self.memory_limit_bytes = memory_limit_bytes
        self.max_batch_elements = max_batch_elements

    def optimize(self, sample_input: Any) -> BatchOptimization:
        values = prepare_input(sample_input)
        sample_count = len(values)
        sample_bytes = int(values[0].nbytes)
        trials: list[BatchTrial] = []
        limitations: list[str] = []
        system_memory = get_memory_info()
        rss_observed = current_rss_bytes() is not None
        if self.memory_limit_bytes is not None and not rss_observed:
            limitations.append(
                "Process RSS is unavailable (psutil is not installed); the memory budget could not be enforced."
            )
        for requested in self.batch_sizes:
            evaluated = min(requested, sample_count)
            if self.max_batch_elements is not None and evaluated * values[0].size > self.max_batch_elements:
                limitations.append(
                    f"Batch size {requested} was skipped because it exceeds max_batch_elements={self.max_batch_elements}."
                )
                continue
            batch = values[:evaluated]
            error: str | None = None
            try:
                for _ in range(self.warmup):
                    self.runtime.predict(batch)
            except Exception as exc:
                error = f"warmup failed: {exc}"
            before = resource_snapshot()
            cpu_start = time.process_time()
            latencies: list[float] = []
            if error is None:
                for _ in range(self.repeats):
                    started = time.perf_counter()
                    try:
                        self.runtime.predict(batch)
                    except Exception as exc:
                        error = f"inference failed: {exc}"
                        break
                    latencies.append((time.perf_counter() - started) * 1000.0)
            cpu_seconds = time.process_time() - cpu_start
            after = resource_snapshot()
            # The process-lifetime high-water mark is not attributable to this
            # trial, so only current before/after RSS is used for a hard budget.
            current_values = [
                value for value in (before.get("process_rss_bytes"), after.get("process_rss_bytes")) if value is not None
            ]
            peak = max(current_values) if current_values else None
            memory_ok: bool | None = None
            if self.memory_limit_bytes is not None:
                memory_ok = None if peak is None else peak <= self.memory_limit_bytes
            if latencies:
                median = float(np.median(latencies))
                p95 = float(np.percentile(latencies, 95))
                minimum = float(np.min(latencies))
                maximum = float(np.max(latencies))
                throughput = evaluated * len(latencies) / (sum(latencies) / 1000.0)
            else:
                median = p95 = minimum = maximum = throughput = float("nan")
            trial = BatchTrial(
                requested_batch_size=requested,
                evaluated_batch_size=evaluated,
                repeats=len(latencies),
                latency_ms_median=median,
                latency_ms_p95=p95,
                latency_ms_min=minimum,
                latency_ms_max=maximum,
                samples_per_second=throughput,
                cpu_seconds=cpu_seconds,
                process_rss_before_bytes=before.get("process_rss_bytes"),
                process_rss_after_bytes=after.get("process_rss_bytes"),
                process_rss_peak_bytes=peak,
                input_tensor_bytes=evaluated * sample_bytes,
                memory_ok=memory_ok,
                error=error,
            )
            trials.append(trial)
            if error is not None:
                limitations.append(f"Batch size {requested} failed: {error}")
            if memory_ok is False:
                limitations.append(
                    f"Batch size {requested} exceeded memory_limit_bytes={self.memory_limit_bytes}."
                )
        successful = [
            trial for trial in trials
            if trial.error is None and trial.latency_ms_median == trial.latency_ms_median and trial.memory_ok is not False
        ]
        selected = max(successful, key=lambda item: (item.samples_per_second, -item.requested_batch_size)) if successful else None
        if selected is None:
            status = "no_batch_passed"
        elif self.memory_limit_bytes is not None and not rss_observed:
            status = "latency_only_memory_unverified"
        elif self.memory_limit_bytes is not None:
            status = "throughput_optimized_within_memory_budget"
        else:
            status = "throughput_optimized_memory_unverified"
        limitations.append(
            "Batch optimization measures this host and these synthetic inputs only; re-benchmark on the edge target."
        )
        limitations.append(
            "Process RSS is sampled before and after each batch; transient in-batch memory peaks may be missed."
        )
        if system_memory.get("available_bytes") is None:
            limitations.append("Host memory information was unavailable.")
        resources = {
            "process_rss_start_bytes": trials[0].process_rss_before_bytes if trials else None,
            "process_rss_end_bytes": trials[-1].process_rss_after_bytes if trials else None,
            "process_rss_peak_bytes": max(
                (trial.process_rss_peak_bytes for trial in trials if trial.process_rss_peak_bytes is not None),
                default=None,
            ),
            "cpu_seconds_total": sum(trial.cpu_seconds for trial in trials),
            "memory_limit_bytes": self.memory_limit_bytes,
            "memory_measurement_available": rss_observed,
            "system_memory": system_memory,
        }
        return BatchOptimization(
            selected_batch_size=None if selected is None else selected.evaluated_batch_size,
            status=status,
            trials=trials,
            resources=resources,
            limitations=list(dict.fromkeys(limitations)),
        )


def optimize_batch_size(runtime: DeploymentRuntime, sample_input: Any, **kwargs: Any) -> BatchOptimization:
    return BatchSizeOptimizer(runtime, **kwargs).optimize(sample_input)


def benchmark_inference(runtime: DeploymentRuntime, sample_input: Any, **kwargs: Any) -> BatchOptimization:
    """Alias for the low-memory batch-size benchmark/optimizer."""
    return optimize_batch_size(runtime, sample_input, **kwargs)


__all__ = [
    "BatchOptimization", "BatchSizeOptimizer", "BatchTrial", "benchmark_inference",
    "current_rss_bytes", "optimize_batch_size", "resource_snapshot",
]
