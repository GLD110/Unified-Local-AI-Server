from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .config import Settings
from .utils import safe_name_from_path

log = logging.getLogger("ai_server.loader")


class ModelNotFoundError(Exception):
    pass


class ModelLoadError(Exception):
    pass


@dataclass
class ModelSpec:
    key: str
    path: Path
    kind: str  # "llm" | "diffusion" | "speech"
    loader: Callable[[], Any]
    loaded: bool = False
    instance: Any = None
    meta: Dict[str, Any] | None = None

    def get(self) -> Any:
        if self.loaded:
            return self.instance
        try:
            self.instance = self.loader()
            self.loaded = True
            return self.instance
        except Exception as e:  # noqa: BLE001
            raise ModelLoadError(f"Failed to load {self.kind} model '{self.key}' from {self.path}") from e


class UnifiedModelRegistry:
    """
    Lazy registry:
    - scans filesystem at startup to discover available model specs
    - loads the actual models only when requested
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm: Dict[str, ModelSpec] = {}
        self.diffusion: Dict[str, ModelSpec] = {}
        self.speech: Dict[str, ModelSpec] = {}

        self._default_llm: str | None = None
        self._default_diffusion: str | None = None
        self._default_speech: str | None = None

    def scan_all(self) -> None:
        self.llm = self._scan_llm(self.settings.llm_dir)
        self.diffusion = self._scan_diffusion(self.settings.diffusion_dir)
        self.speech = self._scan_speech(self.settings.speech_dir)

        self._default_llm = self._default_llm or self.settings.default_llm or next(iter(self.llm.keys()), None)
        self._default_diffusion = (
            self._default_diffusion or self.settings.default_diffusion or next(iter(self.diffusion.keys()), None)
        )
        self._default_speech = self._default_speech or self.settings.default_speech or next(iter(self.speech.keys()), None)

        log.info(
            "Model scan complete: llm=%s diffusion=%s speech=%s",
            list(self.llm.keys()),
            list(self.diffusion.keys()),
            list(self.speech.keys()),
        )

    def available(self) -> Dict[str, Any]:
        return {
            "llm": sorted(self.llm.keys()),
            "diffusion": sorted(self.diffusion.keys()),
            "speech": sorted(self.speech.keys()),
            "defaults": {
                "llm": self._default_llm,
                "diffusion": self._default_diffusion,
                "speech": self._default_speech,
            },
        }

    def resolve_key(self, kind: str, key: Optional[str]) -> str:
        if kind == "llm":
            chosen = key or self._default_llm
            if not chosen:
                raise ModelNotFoundError("No LLM models found. Place a .gguf file in models/llm/.")
            if chosen not in self.llm:
                raise ModelNotFoundError(f"Unknown LLM model '{chosen}'. Available: {sorted(self.llm.keys())}")
            return chosen
        if kind == "diffusion":
            chosen = key or self._default_diffusion
            if not chosen:
                raise ModelNotFoundError(
                    "No diffusion models found. Place a diffusers folder or .safetensors in models/diffusion/."
                )
            if chosen not in self.diffusion:
                raise ModelNotFoundError(f"Unknown diffusion model '{chosen}'. Available: {sorted(self.diffusion.keys())}")
            return chosen
        if kind == "speech":
            chosen = key or self._default_speech
            if not chosen:
                raise ModelNotFoundError("No speech models found. Place a .onnx file in models/speech/.")
            if chosen not in self.speech:
                raise ModelNotFoundError(f"Unknown speech model '{chosen}'. Available: {sorted(self.speech.keys())}")
            return chosen
        raise ValueError(f"Unknown kind: {kind}")

    def get_model(self, kind: str, key: Optional[str]) -> Any:
        resolved = self.resolve_key(kind, key)
        spec = {"llm": self.llm, "diffusion": self.diffusion, "speech": self.speech}[kind][resolved]
        return spec.get()

    def _scan_llm(self, llm_dir: Path) -> Dict[str, ModelSpec]:
        specs: Dict[str, ModelSpec] = {}
        if not llm_dir.exists():
            return specs

        for p in sorted(llm_dir.glob("*.gguf")):
            key = safe_name_from_path(p)

            def make_loader(path: Path) -> Callable[[], Any]:
                def _load() -> Any:
                    from llama_cpp import Llama  # lazy import

                    log.info("Loading GGUF LLM '%s' from %s", key, path)
                    return Llama(model_path=str(path))

                return _load

            specs[key] = ModelSpec(key=key, path=p, kind="llm", loader=make_loader(p), meta={"format": "gguf"})

        return specs

    def _scan_diffusion(self, diffusion_dir: Path) -> Dict[str, ModelSpec]:
        specs: Dict[str, ModelSpec] = {}
        if not diffusion_dir.exists():
            return specs

        # Prefer subfolders (diffusers format)
        for d in sorted([p for p in diffusion_dir.iterdir() if p.is_dir()]):
            key = d.name

            def make_loader(path: Path, model_key: str) -> Callable[[], Any]:
                def _load() -> Any:
                    import torch
                    from diffusers import StableDiffusionPipeline

                    use_cuda = torch.cuda.is_available()
                    device = "cuda" if use_cuda else "cpu"
                    torch_dtype = torch.float16 if use_cuda else torch.float32

                    log.info("Loading diffusion pipeline '%s' from %s (device=%s)", model_key, path, device)
                    pipe = StableDiffusionPipeline.from_pretrained(
                        str(path),
                        torch_dtype=torch_dtype,
                        safety_checker=None,
                    )
                    pipe = pipe.to(device)
                    return pipe

                return _load

            specs[key] = ModelSpec(
                key=key,
                path=d,
                kind="diffusion",
                loader=make_loader(d, key),
                meta={"format": "diffusers_folder"},
            )

        # Also support single-file .safetensors (diffusers from_single_file)
        for p in sorted(diffusion_dir.glob("*.safetensors")):
            key = safe_name_from_path(p)
            if key in specs:
                continue

            def make_loader(path: Path, model_key: str) -> Callable[[], Any]:
                def _load() -> Any:
                    import torch
                    from diffusers import StableDiffusionPipeline

                    use_cuda = torch.cuda.is_available()
                    device = "cuda" if use_cuda else "cpu"
                    torch_dtype = torch.float16 if use_cuda else torch.float32

                    log.info("Loading diffusion single-file '%s' from %s (device=%s)", model_key, path, device)
                    pipe = StableDiffusionPipeline.from_single_file(
                        str(path),
                        torch_dtype=torch_dtype,
                        safety_checker=None,
                    )
                    pipe = pipe.to(device)
                    return pipe

                return _load

            specs[key] = ModelSpec(
                key=key,
                path=p,
                kind="diffusion",
                loader=make_loader(p, key),
                meta={"format": "safetensors_single_file"},
            )

        return specs

    def _scan_speech(self, speech_dir: Path) -> Dict[str, ModelSpec]:
        specs: Dict[str, ModelSpec] = {}
        if not speech_dir.exists():
            return specs

        for p in sorted(speech_dir.glob("*.onnx")):
            key = safe_name_from_path(p)

            def make_loader(path: Path, model_key: str) -> Callable[[], Any]:
                def _load() -> Any:
                    import onnxruntime as ort

                    providers = ["CPUExecutionProvider"]
                    # Use CUDA provider if available in the installed runtime.
                    available = ort.get_available_providers()
                    if "CUDAExecutionProvider" in available:
                        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

                    log.info("Loading ONNX speech model '%s' from %s (providers=%s)", model_key, path, providers)
                    sess = ort.InferenceSession(str(path), providers=providers)
                    return sess

                return _load

            specs[key] = ModelSpec(key=key, path=p, kind="speech", loader=make_loader(p, key), meta={"format": "onnx"})

        return specs

