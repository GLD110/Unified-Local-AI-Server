from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from core.loader import UnifiedModelRegistry

log = logging.getLogger("ai_server.llm_service")


class LLMService:
    def __init__(self, registry: UnifiedModelRegistry):
        self.registry = registry

    def generate(self, prompt: str, *, model_key: Optional[str] = None, max_tokens: int = 256) -> Dict[str, Any]:
        llm = self.registry.get_model("llm", model_key)

        # llama-cpp-python supports multiple calling styles depending on version.
        # Prefer create_completion when available; fallback to __call__.
        try:
            if hasattr(llm, "create_completion"):
                out = llm.create_completion(prompt=prompt, max_tokens=max_tokens)
                text = out["choices"][0]["text"]
            else:
                out = llm(prompt, max_tokens=max_tokens)
                text = out["choices"][0]["text"]
        except Exception as e:  # noqa: BLE001
            log.exception("LLM generation failed")
            raise RuntimeError("LLM generation failed") from e

        return {"response": (text or "").strip()}

