"""Reusable bounded real-time streaming infrastructure for OncoVerse.

The synthetic source is exported for convenience but is strictly for testing.
No API routes or application lifecycle wiring are installed by this package.
"""

from .contracts import (
    MemoryReceiver,
    ReplayUnavailableError,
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
)
from .engine import StreamDataValidator, StreamEngine, StreamEngineConfig
from .inference import ModelSuitability, StreamPrediction, StreamingInference
from .monitoring import StreamMetrics
from .session import PredictionHistory, StreamSession, StreamSessionManager
from .synthetic import SyntheticStreamSource
from .windows import (
    TimestampSynchronizer,
    Window,
    WindowBuffer,
    WindowManager,
    window_signal,
)

__all__ = [
    "MemoryReceiver",
    "ModelSuitability",
    "PredictionHistory",
    "ReplayUnavailableError",
    "SequenceDropDetector",
    "SessionError",
    "StreamBackpressureError",
    "StreamChunk",
    "StreamDataValidator",
    "StreamEngine",
    "StreamEngineConfig",
    "StreamMetrics",
    "StreamPrediction",
    "StreamProcessingError",
    "StreamReceiver",
    "StreamSession",
    "StreamSessionManager",
    "StreamSource",
    "StreamState",
    "StreamValidator",
    "StreamingError",
    "StreamingInference",
    "SyntheticStreamSource",
    "TimestampSynchronizer",
    "Window",
    "WindowBuffer",
    "WindowManager",
    "window_signal",
]
