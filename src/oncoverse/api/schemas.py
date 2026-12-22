from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class PredictionRequest(BaseModel):
    checkpoint: str
    records: list[dict[str, Any]] | None = None
    rows: list[list[Any]] | None = None
    columns: list[str] | None = None
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_input(self):
        if (self.records is None) == (self.rows is None):
            raise ValueError("Provide exactly one of records or rows")
        if self.rows is not None and (not self.rows or not self.columns):
            raise ValueError("rows require non-empty columns")
        if self.rows is not None and any(len(row) != len(self.columns or []) for row in self.rows):
            raise ValueError("Each row must match the number of columns")
        if self.records is not None and not self.records:
            raise ValueError("records must not be empty")
        return self


class ExperimentRunRequest(BaseModel):
    config: dict[str, Any]
    name: str | None = None
    background: bool = True


class DataInspectResponse(BaseModel):
    filename: str
    format: str
    summary: dict[str, Any]
    validation: dict[str, Any]


class PredictionResponse(BaseModel):
    checkpoint: str
    n_predictions: int
    predictions: list[dict[str, Any]]
    task: str


class ExperimentRunResponse(BaseModel):
    status: str
    job_id: str | None = None
    experiment: dict[str, Any] | None = None
    message: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
