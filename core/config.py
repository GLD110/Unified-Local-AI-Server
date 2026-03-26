from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Repo layout
    root_dir: Path
    models_dir: Path
    output_dir: Path

    # Model subfolders
    llm_dir: Path
    diffusion_dir: Path
    speech_dir: Path

    # Defaults (model keys)
    default_llm: str | None = None
    default_diffusion: str | None = None
    default_speech: str | None = None

    # Runtime
    log_level: str = "INFO"


def get_settings() -> Settings:
    root_dir = Path(__file__).resolve().parents[1]  # ai-server/
    models_dir = root_dir / "models"
    output_dir = root_dir / "output"

    llm_dir = models_dir / "llm"
    diffusion_dir = models_dir / "diffusion"
    speech_dir = models_dir / "speech"

    # Default model names are resolved at runtime by loader if None.
    return Settings(
        root_dir=root_dir,
        models_dir=models_dir,
        output_dir=output_dir,
        llm_dir=llm_dir,
        diffusion_dir=diffusion_dir,
        speech_dir=speech_dir,
    )
