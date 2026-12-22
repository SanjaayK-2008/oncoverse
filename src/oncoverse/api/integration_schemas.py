from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class IntegrationOverridesRequest(BaseModel):
    overrides: dict[str, Any] = Field(default_factory=dict)


class PluginConfigureRequest(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)
    enable: bool = True


class IntegrationResponse(BaseModel):
    status: str
    detail: str | None = None
    data: dict[str, Any] | None = None


class BotConfigureRequest(BaseModel):
    enabled: bool = False
    adapters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    notifications: dict[str, Any] = Field(default_factory=dict)
    replace: bool = False

    @field_validator("adapters")
    @classmethod
    def validate_adapter_names(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if len(value) > 100:
            raise ValueError("At most 100 bot adapters may be configured at once")
        return value


class BotAdapterRequest(BaseModel):
    kind: Literal["mock", "webhook", "rest", "telegram", "discord"]
    options: dict[str, Any] = Field(default_factory=dict)
    replace: bool = False


class BotRouteRequest(BaseModel):
    topics: list[str] = Field(min_length=1, max_length=100)
    destination: str = Field(min_length=1, max_length=200)
    enabled: bool = True


class BotEventRequest(BaseModel):
    event_type: str = Field(pattern=r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_*?-]+)+$", max_length=200)
    event_id: str | None = Field(default=None, max_length=200)
    payload: dict[str, Any] = Field(default_factory=dict)


class DeploymentExportRequest(BaseModel):
    checkpoint: str = Field(min_length=1, max_length=1000)
    sample_input: list[list[float]] = Field(min_length=1, max_length=4096)
    trusted_checkpoint: Literal[True]
    export_format: Literal["torchscript", "onnx"] = "torchscript"
    deployment_name: str = Field(default="model", min_length=1, max_length=100)
    device: Literal["cpu", "cuda"] = "cpu"
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 2, 4], min_length=1, max_length=8)
    repeats: int = Field(default=3, ge=1, le=10)
    warmup: int = Field(default=1, ge=0, le=5)
    benchmark: bool = True
    overwrite: bool = False
    atol: float = Field(default=1e-4, ge=0, le=1)
    rtol: float = Field(default=1e-4, ge=0, le=1)

    @field_validator("batch_sizes")
    @classmethod
    def validate_batch_sizes(cls, value: list[int]) -> list[int]:
        if any(item < 1 or item > 4096 for item in value) or len(set(value)) != len(value):
            raise ValueError("batch_sizes must be unique integers from 1 to 4096")
        return sorted(value)

    @field_validator("sample_input")
    @classmethod
    def validate_sample_input(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) > 4096 or any(len(row) > 4096 for row in value):
            raise ValueError("sample_input dimensions must not exceed 4096")
        width = len(value[0])
        if width == 0 or any(len(row) != width for row in value):
            raise ValueError("sample_input must be a non-empty rectangular matrix")
        if sum(len(row) for row in value) > 1_000_000:
            raise ValueError("sample_input contains too many values")
        return value


class DeploymentVerifyRequest(BaseModel):
    metadata: str = Field(min_length=1, max_length=1000)
