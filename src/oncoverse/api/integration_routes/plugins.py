from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ...core.exceptions import OncoVerseError
from ...integrations.registry import library_statuses
from ...integrations.runtime import INTEGRATION_RUNTIME
from ..dependencies import integration_rate_limit, require_integration_api_key
from ..integration_schemas import IntegrationOverridesRequest, IntegrationResponse, PluginConfigureRequest

router = APIRouter(
    prefix="/integrations",
    tags=["integrations"],
    dependencies=[Depends(require_integration_api_key), Depends(integration_rate_limit)],
)


@router.get("")
def integration_status() -> dict:
    return INTEGRATION_RUNTIME.status()


@router.get("/config")
def get_integration_config() -> dict:
    return {"status": "ok", "config": INTEGRATION_RUNTIME.config}


@router.patch("/config", response_model=IntegrationResponse)
def update_integration_config(request: IntegrationOverridesRequest) -> IntegrationResponse:
    try:
        config = INTEGRATION_RUNTIME.update(request.overrides)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="updated", data=config)


@router.get("/plugins")
def list_plugins() -> dict:
    plugins = INTEGRATION_RUNTIME.plugins.list()
    return {"count": len(plugins), "plugins": plugins}


@router.get("/dependencies")
def integration_dependencies() -> dict:
    extras = {"data-formats", "dataset-sources", "bci", "hardware", "deployment"}
    statuses = [status for status in library_statuses() if status.spec.extra in extras]
    return {
        "count": len(statuses),
        "dependencies": [
            {
                "package": status.spec.package, "import_name": status.spec.import_name,
                "extra": status.spec.extra, "purpose": status.spec.purpose,
                "installed": status.installed, "available": status.available,
                "version": status.version, "compatible": status.compatible, "detail": status.detail,
            }
            for status in statuses
        ],
    }


@router.post("/plugins/{name}/configure", response_model=IntegrationResponse)
def configure_plugin(name: str, request: PluginConfigureRequest) -> IntegrationResponse:
    try:
        result = INTEGRATION_RUNTIME.plugins.configure(name, request.config)
        if request.enable:
            result = INTEGRATION_RUNTIME.plugins.enable(name)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="configured", data=result)


@router.post("/plugins/{name}/enable", response_model=IntegrationResponse)
def enable_plugin(name: str) -> IntegrationResponse:
    try:
        result = INTEGRATION_RUNTIME.plugins.enable(name)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="enabled", data=result)


@router.post("/plugins/{name}/disable", response_model=IntegrationResponse)
def disable_plugin(name: str) -> IntegrationResponse:
    try:
        result = INTEGRATION_RUNTIME.plugins.disable(name)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="disabled", data=result)


@router.get("/plugins/{name}/health")
def plugin_health(name: str) -> dict:
    try:
        return INTEGRATION_RUNTIME.plugins.health(name)
    except OncoVerseError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
