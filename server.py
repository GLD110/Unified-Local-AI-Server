from __future__ import annotations

import logging
import time
from typing import Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from core.config import get_settings
from core.loader import ModelLoadError, ModelNotFoundError, UnifiedModelRegistry
from core.router import build_router
from core.utils import ensure_dir, json_error, setup_logging
from services.image_service import ImageService

log = logging.getLogger("ai_server")


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    ensure_dir(settings.models_dir)
    ensure_dir(settings.llm_dir)
    ensure_dir(settings.diffusion_dir)
    ensure_dir(settings.speech_dir)
    ensure_dir(settings.output_dir)

    registry = UnifiedModelRegistry(settings)
    registry.scan_all()  # discover specs, does not load heavy models

    image_service = ImageService(registry, settings.output_dir)

    app = FastAPI(title="Unified Local AI Server", version="1.0.0")
    app.include_router(build_router(registry, image_service))

    @app.exception_handler(ModelNotFoundError)
    async def _model_not_found(_: Request, exc: ModelNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content=json_error(str(exc), code="model_not_found"))

    @app.exception_handler(ModelLoadError)
    async def _model_load_error(_: Request, exc: ModelLoadError) -> JSONResponse:
        return JSONResponse(status_code=500, content=json_error(str(exc), code="model_load_error"))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:  # noqa: BLE001
        log.exception("Unhandled error")
        return JSONResponse(status_code=500, content=json_error("Internal server error", code="internal_error"))

    @app.middleware("http")
    async def request_logging(request: Request, call_next: Callable[[Request], Response]) -> Response:
        start = time.time()
        status_code: int | str = "ERR"
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except Exception as exc:  # noqa: BLE001
            log.exception("Request failed: %s %s", request.method, request.url.path)
            status_code = 500
            return JSONResponse(status_code=500, content=json_error("Internal server error", code="internal_error"))
        finally:
            dur_ms = int((time.time() - start) * 1000)
            log.info("%s %s -> %s (%sms)", request.method, request.url.path, status_code, dur_ms)

    return app


app = create_app()

