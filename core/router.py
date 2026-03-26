from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from core.loader import UnifiedModelRegistry
from services.image_service import ImageService
from services.llm_service import LLMService
from services.speech_service import SpeechService


class TextRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(256, ge=1, le=4096)


class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    filename: str = Field("image.png", min_length=1)


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1)


def build_router(registry: UnifiedModelRegistry, image_service: ImageService) -> APIRouter:
    r = APIRouter()
    llm_service = LLMService(registry)
    speech_service = SpeechService(registry)

    @r.get("/")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "models": registry.available()}

    @r.post("/text")
    def text(req: TextRequest, model: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        return llm_service.generate(req.prompt, model_key=model, max_tokens=req.max_tokens)

    @r.post("/image")
    def image(req: ImageRequest, model: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        return image_service.generate(req.prompt, model_key=model, filename=req.filename)

    @r.post("/speech")
    def speech(req: SpeechRequest, model: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        return speech_service.run(req.input, model_key=model)

    return r

