from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from core.loader import UnifiedModelRegistry
from core.utils import ensure_dir

log = logging.getLogger("ai_server.image_service")


class ImageService:
    def __init__(self, registry: UnifiedModelRegistry, output_dir: Path):
        self.registry = registry
        self.output_dir = ensure_dir(output_dir)

    def generate(self, prompt: str, *, model_key: Optional[str] = None, filename: str = "image.png") -> Dict[str, Any]:
        pipe = self.registry.get_model("diffusion", model_key)

        try:
            result = pipe(prompt)
            image = result.images[0]
        except Exception as e:  # noqa: BLE001
            log.exception("Image generation failed")
            raise RuntimeError("Image generation failed") from e

        out_path = self.output_dir / filename
        image.save(out_path)

        return {"image_path": str(out_path.as_posix())}

