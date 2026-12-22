from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from ...core.exceptions import OncoVerseError
from ...integrations.bots import IntegrationEvent, IntegrationManager, WebhookReceiver
from ...integrations.bots.security import PayloadGuard
from ...integrations.runtime import INTEGRATION_RUNTIME
from ..dependencies import integration_rate_limit, require_integration_api_key
from ..integration_schemas import (
    BotAdapterRequest,
    BotConfigureRequest,
    BotEventRequest,
    BotRouteRequest,
    IntegrationResponse,
)

router = APIRouter(
    prefix="/integrations/bots",
    tags=["integrations"],
    dependencies=[Depends(require_integration_api_key), Depends(integration_rate_limit)],
)
webhook_router = APIRouter(
    prefix="/integrations/bots/webhook",
    tags=["integrations"],
    dependencies=[Depends(integration_rate_limit)],
)

_MANAGER: IntegrationManager | None = None
_RECEIVER: WebhookReceiver | None = None
_RECEIVER_ID: str | None = None
_GUARD = PayloadGuard(max_bytes=64 * 1024)


def get_bot_manager() -> IntegrationManager:
    global _MANAGER
    if _MANAGER is None:
        settings = dict(INTEGRATION_RUNTIME.config.get("bots", {}))
        settings.setdefault("enabled", False)
        settings.setdefault("adapters", {})
        _MANAGER = IntegrationManager(settings)
    return _MANAGER


def get_webhook_receiver() -> WebhookReceiver:
    global _RECEIVER, _RECEIVER_ID
    settings = INTEGRATION_RUNTIME.config.get("bots", {}).get("webhook_receiver")
    if not isinstance(settings, dict):
        raise HTTPException(status_code=503, detail="Incoming webhook receiver is not configured")
    identity = repr(sorted(settings.items()))
    if _RECEIVER is None or _RECEIVER_ID != identity:
        try:
            _RECEIVER = WebhookReceiver(**settings)
        except (TypeError, ValueError, OncoVerseError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid webhook receiver configuration: {exc}") from exc
        _RECEIVER_ID = identity
    return _RECEIVER


@router.get("")
def bot_status() -> dict[str, Any]:
    return {
        "research_only": True,
        "synthetic_delivery_is_not_real_connectivity": True,
        **get_bot_manager().status(),
    }


@router.post("/configure", response_model=IntegrationResponse)
def configure_bots(request: BotConfigureRequest) -> IntegrationResponse:
    try:
        get_bot_manager().configure(
            {"enabled": request.enabled, "adapters": request.adapters, "notifications": request.notifications},
            replace=request.replace,
        )
        status = get_bot_manager().status()
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="configured", data=status)


@router.post("/adapters", response_model=IntegrationResponse)
def create_bot_adapter(name: str, request: BotAdapterRequest) -> IntegrationResponse:
    if not name.strip() or len(name) > 200:
        raise HTTPException(status_code=400, detail="Adapter name must contain 1 to 200 characters")
    manager = get_bot_manager()
    if name.strip() in manager.names() and not request.replace:
        raise HTTPException(status_code=409, detail="Adapter already exists; set replace=true to replace it")
    try:
        adapter = manager.create(name.strip(), request.kind, **request.options)
        status = manager.status(adapter.name)
    except (OncoVerseError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="configured", data=status)


@router.post("/adapters/{name}/connect", response_model=IntegrationResponse)
def connect_bot_adapter(name: str) -> IntegrationResponse:
    try:
        result = get_bot_manager().connect(name)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="completed", data=result)


@router.post("/adapters/{name}/disconnect", response_model=IntegrationResponse)
def disconnect_bot_adapter(name: str) -> IntegrationResponse:
    try:
        result = get_bot_manager().disconnect(name)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="completed", data=result)


@router.delete("/adapters/{name}", response_model=IntegrationResponse)
def remove_bot_adapter(name: str) -> IntegrationResponse:
    try:
        adapter = get_bot_manager().registry.remove(name)
    except OncoVerseError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return IntegrationResponse(status="removed", data={"name": adapter.name, "kind": adapter.kind})


@router.post("/routes", response_model=IntegrationResponse)
def add_bot_route(request: BotRouteRequest) -> IntegrationResponse:
    try:
        route_id = get_bot_manager().route(request.topics, request.destination, enabled=request.enabled)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(status="created", data={"route_id": route_id})


@router.delete("/routes/{route_id}", response_model=IntegrationResponse)
def remove_bot_route(route_id: str) -> IntegrationResponse:
    get_bot_manager().bus.unsubscribe(route_id)
    return IntegrationResponse(status="removed", data={"route_id": route_id})


@router.post("/events", response_model=IntegrationResponse)
def publish_bot_event(request: BotEventRequest) -> IntegrationResponse:
    try:
        event = _GUARD.prepare(request.model_dump(), allow_sensitive_data=False)
        results = get_bot_manager().notify(IntegrationEvent.from_mapping(event))
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(
        status="published",
        data={"count": len(results), "results": [result.to_dict() for result in results]},
    )


@router.get("/notifications")
def notification_status() -> dict[str, Any]:
    manager = get_bot_manager()
    return {
        **manager.notifications.status(),
        "history": [item.to_dict() for item in manager.notifications.history(limit=100)],
    }


@webhook_router.post("")
async def receive_webhook(request: Request) -> IntegrationResponse:
    receiver = get_webhook_receiver()
    body = await request.body()
    if len(body) > receiver.max_body_bytes:
        raise HTTPException(status_code=413, detail="Webhook body exceeds configured limit")
    try:
        event = receiver.handle(dict(request.headers), body)
        results = get_bot_manager().publish(event)
    except OncoVerseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IntegrationResponse(
        status="accepted",
        data={"event_id": event.event_id, "results": [result.to_dict() for result in results]},
    )


__all__ = ["router", "webhook_router", "get_bot_manager"]
