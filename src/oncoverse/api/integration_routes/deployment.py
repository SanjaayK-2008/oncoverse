from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ...core.exceptions import OncoVerseError
from ...core.paths import resolve_path
from ...integrations.deployment import export_and_validate, verify_deployment_artifact
from ...integrations.runtime import INTEGRATION_RUNTIME
from ..dependencies import get_checkpoint_path, integration_rate_limit, require_integration_api_key
from ..integration_schemas import DeploymentExportRequest, DeploymentVerifyRequest, IntegrationResponse

router = APIRouter(
    prefix="/integrations/deployment",
    tags=["integrations"],
    dependencies=[Depends(require_integration_api_key), Depends(integration_rate_limit)],
)


@router.get("")
def deployment_status() -> dict:
    return {
        "deployment_performed": False,
        "clinical_validation_performed": False,
        "output_dir": INTEGRATION_RUNTIME.config["deployment"]["output_dir"],
        "supported_formats": ["torchscript", "onnx"],
        "checkpoint_trust_required": True,
    }


@router.post("/export", response_model=IntegrationResponse)
def export_deployment(request: DeploymentExportRequest) -> IntegrationResponse:
    try:
        checkpoint = get_checkpoint_path(request.checkpoint)
        output_dir = resolve_path(INTEGRATION_RUNTIME.config["deployment"]["output_dir"])
        report = export_and_validate(
            checkpoint,
            output_dir,
            request.sample_input,
            export_format=request.export_format,
            device=request.device,
            batch_sizes=tuple(request.batch_sizes),
            repeats=request.repeats,
            warmup=request.warmup,
            benchmark=request.benchmark,
            trusted_checkpoint=request.trusted_checkpoint,
            deployment_name=request.deployment_name,
            overwrite=request.overwrite,
            atol=request.atol,
            rtol=request.rtol,
        )
    except (OncoVerseError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status=report.deployment_status, data=report.as_dict())


@router.post("/verify", response_model=IntegrationResponse)
def verify_deployment(request: DeploymentVerifyRequest) -> IntegrationResponse:
    try:
        metadata = resolve_path(request.metadata)
        result = verify_deployment_artifact(metadata)
    except (OncoVerseError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="verified", data=result)


__all__ = ["router"]
