from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
import pandas as pd

from .. import __version__
from ..core.config import validate_config
from ..core.exceptions import DataValidationError, InferenceError, OncoVerseError
from ..core.paths import ARTIFACTS_DIR, resolve_path
from ..data.loader import dataset_summary, load_dataset
from ..data.validation import validate_dataset
from ..experiments.experiment import ExperimentRunner
from ..experiments.tracker import ExperimentTracker
from ..inference.predictor import Predictor
from ..models.factory import available_models
from ..utils.device import device_info
from ..utils.helpers import make_experiment_id
from ..utils.io import write_json
from .dependencies import get_checkpoint_path, get_tracker
from .schemas import DataInspectResponse, ExperimentRunRequest, ExperimentRunResponse, PredictionRequest, PredictionResponse
from .uploads import MAX_UPLOAD_BYTES, read_upload

router = APIRouter()
UPLOAD_EXTENSIONS = {".csv", ".tsv", ".json", ".xlsx", ".xls", ".parquet", ".pq", ".npy"}


@router.get("/")
def project_status() -> dict[str, Any]:
    return {
        "name": "OncoVerse", "version": __version__, "status": "ready",
        "description": "Modular computational oncology machine learning research platform.",
        "notice": "Research use only; not a clinical diagnostic system.",
        "docs": "/docs", "openapi": "/openapi.json",
    }


@router.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat(), "version": __version__}


@router.get("/system")
def system() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "torch", "fastapi", "pydantic"]
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"device": device_info(), "packages": versions, "artifacts_dir": str(ARTIFACTS_DIR)}


@router.get("/models")
def models() -> dict[str, Any]:
    descriptions = available_models()
    return {"count": len(descriptions), "models": descriptions}


@router.get("/experiments")
def list_experiments(status: str | None = None, limit: int | None = None, tracker: ExperimentTracker = Depends(get_tracker)) -> dict[str, Any]:
    records = tracker.list(status=status, limit=limit)
    return {"count": len(records), "experiments": records}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, tracker: ExperimentTracker = Depends(get_tracker)) -> dict[str, Any]:
    try:
        return tracker.get(experiment_id)
    except OncoVerseError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    return read_upload(file, extensions=UPLOAD_EXTENSIONS)


@router.post("/data/inspect", response_model=DataInspectResponse)
def inspect_uploaded_data(file: UploadFile = File(...), target: str | None = Form(None)) -> DataInspectResponse:
    content, suffix = _read_upload(file)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(content)
            temporary_path = Path(temporary.name)
        data = load_dataset(temporary_path)
        summary = dataset_summary(data, target=target)
        report = validate_dataset(data, target=target)
        return DataInspectResponse(filename=file.filename or "upload", format=suffix.lstrip("."), summary=summary, validation=report.to_dict())
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    path = get_checkpoint_path(request.checkpoint)
    predictor = Predictor(path)
    if request.records is not None:
        data = pd.DataFrame(request.records)
    else:
        data = pd.DataFrame(request.rows, columns=request.columns)
    predictions = predictor.predict_records(data, threshold=request.threshold)
    return PredictionResponse(checkpoint=str(path), n_predictions=len(predictions), predictions=predictions, task=predictor.task)


@router.post("/predict/upload", response_model=PredictionResponse)
def predict_upload(
    checkpoint: str = Form(...), file: UploadFile = File(...), threshold: float = Form(0.5, ge=0.0, le=1.0)
) -> PredictionResponse:
    path = get_checkpoint_path(checkpoint)
    content, suffix = _read_upload(file)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(content)
            temporary_path = Path(temporary.name)
        data = load_dataset(temporary_path)
        predictor = Predictor(path)
        predictions = predictor.predict_records(data, threshold=threshold)
        return PredictionResponse(checkpoint=str(path), n_predictions=len(predictions), predictions=predictions, task=predictor.task)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _run_experiment_job(job_id: str, config: dict[str, Any], name: str | None, tracker: ExperimentTracker) -> None:
    jobs_dir = ARTIFACTS_DIR / "jobs"
    status_path = jobs_dir / f"{job_id}.json"
    try:
        record = ExperimentRunner(tracker=tracker, artifacts_dir=ARTIFACTS_DIR).run(config, name=name)
        write_json(status_path, {"job_id": job_id, "status": "completed", "experiment_id": record["experiment_id"], "checkpoint": record.get("checkpoint")})
    except Exception as exc:
        write_json(status_path, {"job_id": job_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})


@router.post("/experiments/run", response_model=ExperimentRunResponse)
def run_experiment_endpoint(
    request: ExperimentRunRequest, background_tasks: BackgroundTasks, tracker: ExperimentTracker = Depends(get_tracker)
) -> ExperimentRunResponse:
    try:
        config = validate_config(request.config)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not request.background:
        record = ExperimentRunner(tracker=tracker, artifacts_dir=ARTIFACTS_DIR).run(config, name=request.name)
        return ExperimentRunResponse(status="completed", experiment=record, message="Experiment completed")
    job_id = make_experiment_id(request.name or "api-experiment")
    write_json(ARTIFACTS_DIR / "jobs" / f"{job_id}.json", {"job_id": job_id, "status": "queued"})
    background_tasks.add_task(_run_experiment_job, job_id, config, request.name, tracker)
    return ExperimentRunResponse(status="accepted", job_id=job_id, message="Experiment queued for local background execution")
