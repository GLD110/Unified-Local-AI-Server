from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from core.loader import UnifiedModelRegistry

log = logging.getLogger("ai_server.speech_service")


def _load_wav_mono_float32(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """
    Minimal WAV loader using stdlib wave.
    Supports PCM int16/int32/uint8 and float32 WAVs.
    Returns mono float32 in range [-1, 1] and sample rate.
    """
    p = Path(path)
    with wave.open(str(p), "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        sampwidth = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        # Could be int32 or float32; assume int32 unless it looks like float WAV (rare to detect reliably).
        audio_i32 = np.frombuffer(raw, dtype=np.int32).astype(np.float32)
        audio = audio_i32 / 2147483648.0
    elif sampwidth == 1:
        audio_u8 = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        audio = (audio_u8 - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if nch > 1:
        audio = audio.reshape(-1, nch).mean(axis=1)

    return audio.astype(np.float32), sr


class SpeechService:
    def __init__(self, registry: UnifiedModelRegistry):
        self.registry = registry

    def run(self, input_value: str, *, model_key: Optional[str] = None) -> Dict[str, Any]:
        """
        Generic ONNX runner:
        - If input_value points to an existing .wav file, it attempts to run inference using the first model input.
        - If input_value is plain text, it returns it (unless you provide a TTS ONNX expecting text tokens).

        This is intentionally generic because ONNX speech models vary widely (Whisper, Vosk, TTS, etc.).
        """
        sess = self.registry.get_model("speech", model_key)

        p = Path(input_value)
        if p.exists() and p.suffix.lower() == ".wav":
            try:
                audio, sr = _load_wav_mono_float32(p)
                inputs = sess.get_inputs()
                if not inputs:
                    raise RuntimeError("ONNX model has no inputs")

                first = inputs[0]
                in_name = first.name

                # Common convention for audio models: [batch, time]
                x = audio[np.newaxis, :]
                feed = {in_name: x}

                # If model expects a sample rate input, try to populate it.
                for inp in inputs[1:]:
                    if inp.name.lower() in {"sr", "sample_rate", "sampling_rate"}:
                        feed[inp.name] = np.array([sr], dtype=np.int64)

                out = sess.run(None, feed)
                return {"result": out}
            except Exception as e:  # noqa: BLE001
                log.exception("Speech inference failed for wav input")
                raise RuntimeError(
                    "Speech inference failed. This ONNX model may require custom preprocessing/postprocessing."
                ) from e

        # Text input fallback
        return {"result": input_value}

