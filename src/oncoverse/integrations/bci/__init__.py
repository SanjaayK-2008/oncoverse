"""Dedicated general-purpose BCI/EEG integration subsystem.

Importing this package does not import LSL, BrainFlow, or serial SDKs. Device
adapters provide raw acquisition only; processing, protocols, recording, replay,
and inference are explicit layers. Nothing here performs physical actuation or
assumes a clinical/cancer-diagnosis task.
"""

from .base import BCIEvent, BaseBCIDevice, ChannelInfo, DeviceInfo, DeviceState, EventType, StreamChunk
from .brainflow import BrainFlowBCIDevice, BrainFlowDevice
from .channels import ChannelMapper, ChannelMapping, convert_channel_units, map_channels
from .events import EventBus, EventSynchronizer, Marker, MarkerBus, synchronize_events
from .exceptions import (
    AcquisitionError, BCIError, BCIAcquisitionError, BCIConnectionError,
    BCIProtocolError, BCIRecordingError, ConnectionError, ProtocolError,
    RecordingError,
)
from .inference import (
    BCIDecoder, BCIInferenceBridge, BCIPrediction, EEGInferenceBridge,
    PredictionLogger, infer_from_checkpoint,
)
from .manager import BCIManager
from .lsl import LSLBCIDevice, LSLDevice
from .mock import MockBCIDevice, MockDevice
from .network import NetworkBCIDevice, NetworkDevice
from .processing import (
    ArtifactReport, BCIProcessor, DEFAULT_BANDS, EEGPreprocessor, EEG_PRESETS,
    PRESET_BANDS, ProcessedSignal, ProcessingConfig, SignalProcessor, WindowedData,
    get_preset, get_processing_preset, inspect_artifacts, list_presets, process_signal,
    processing_preset,
)
from .protocols import (
    BCIProtocol, EpochBatch, ERPProtocol, MotorImageryProtocol, ProtocolRunner,
    RestingProtocol, SSVEPProtocol, TrialProtocol, TrialSpec, extract_epochs,
)
from .recording import (
    RECORDING_FORMAT, RECORDING_VERSION, Recorder, Recording, RecordingSession,
    load_recording, save_recording,
)
from .registry import (
    DEVICE_REGISTRY, DeviceRegistration, DeviceRegistry, create_device,
    device_registry, discover_devices, register_device,
)
from .replay import ReplayBCIDevice, ReplayDevice, replay
from .serial import SerialBCIDevice, SerialDevice
from .stream import AcquisitionStream, StreamBuffer, concatenate_chunks, stream_chunks


__version__ = "1.0.0"

__all__ = [
    "AcquisitionError", "AcquisitionStream", "ArtifactReport", "BCIDecoder",
    "BCIError", "BCIEvent", "BCIInferenceBridge", "BCIManager", "BCIPrediction",
    "BCIProcessor", "BCIProtocol", "BCIProtocolError", "BCIAcquisitionError",
    "BCIConnectionError", "BCIRecordingError", "BaseBCIDevice", "BrainFlowBCIDevice",
    "BrainFlowDevice", "ChannelInfo", "ChannelMapper", "ChannelMapping",
    "ConnectionError", "DEFAULT_BANDS", "DEVICE_REGISTRY", "DeviceInfo",
    "DeviceRegistration", "DeviceRegistry", "DeviceState", "EEGInferenceBridge",
    "EEGPreprocessor", "EEG_PRESETS", "EpochBatch", "ERPProtocol", "EventBus",
    "EventSynchronizer", "EventType", "LSLBCIDevice", "LSLDevice", "Marker",
    "MarkerBus", "MockBCIDevice", "MockDevice", "MotorImageryProtocol",
    "NetworkBCIDevice", "NetworkDevice", "PRESET_BANDS", "PredictionLogger",
    "ProcessedSignal", "ProcessingConfig", "ProtocolError", "ProtocolRunner",
    "RECORDING_FORMAT", "RECORDING_VERSION", "Recorder", "Recording",
    "RecordingError", "RecordingSession", "ReplayBCIDevice", "ReplayDevice",
    "RestingProtocol", "SSVEPProtocol", "SerialBCIDevice", "SerialDevice",
    "SignalProcessor", "StreamBuffer", "StreamChunk", "TrialProtocol", "TrialSpec",
    "WindowedData", "convert_channel_units", "create_device", "device_registry",
    "discover_devices", "extract_epochs", "get_preset", "get_processing_preset",
    "infer_from_checkpoint", "inspect_artifacts", "list_presets", "load_recording",
    "map_channels", "process_signal", "processing_preset", "register_device",
    "replay", "save_recording", "stream_chunks", "synchronize_events",
]
