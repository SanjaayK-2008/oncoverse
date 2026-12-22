from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .. import __version__
from ..core.exceptions import OncoVerseError
from .integration_routes import bots_router, bots_webhook_router, deployment_router, plugins_router
from .routes import router


def create_app() -> FastAPI:
    application = FastAPI(
        title="OncoVerse Research API", version=__version__,
        description="Local research infrastructure for oncology machine learning. Not for clinical diagnosis.",
    )
    application.include_router(router)
    application.include_router(plugins_router)
    application.include_router(bots_router)
    application.include_router(bots_webhook_router)
    application.include_router(deployment_router)

    @application.exception_handler(OncoVerseError)
    async def oncoverse_error_handler(request: Request, exc: OncoVerseError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"error": type(exc).__name__, "detail": str(exc)})

    return application


app = create_app()
