"""Benchmark real de Piper TTS y Whisper STT en español sobre Radxa Rock 4D."""

from pathlib import Path
import shutil

import numpy as np
import pytest

from src.speech.stt_whisper import WhisperCliSTT
from src.speech.tts_piper import PiperTTS

PIPER_BIN = "/home/radxa/robot/.venv/bin/piper"
PIPER_MODEL = Path("/home/radxa/robot/models/es_AR-daniela-high.onnx")
WHISPER_BIN = "/usr/local/bin/whisper-cli"
WHISPER_TINY = Path("/home/radxa/robot/models/ggml-tiny.bin")
WHISPER_BASE = Path("/home/radxa/robot/models/ggml-base.bin")


def _resample_linear(pcm_bytes: bytes, src_rate: int, dst_rate: int = 16000) -> bytes:
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    if samples.size == 0 or src_rate == dst_rate:
        return pcm_bytes
    n_out = int(round(samples.size * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    resampled = np.interp(x_new, x_old, samples).astype(np.int16)
    return resampled.tobytes()


@pytest.mark.skipif(
    not Path(PIPER_BIN).exists() or not PIPER_MODEL.exists() or not Path(WHISPER_BIN).exists(),
    reason="Requiere Radxa con piper, es_AR-daniela-high.onnx y whisper-cli",
)
async def test_radxa_piper_and_whisper_spanish_roundtrip() -> None:
    tts = PiperTTS(model_path=PIPER_MODEL, piper_binary=PIPER_BIN)
    phrase = "Hola, soy Akis. Es hora de tomar tu medicamento."
    raw_tts = await tts.synthesize_raw(phrase)
    assert len(raw_tts) > 4000
    pcm_16k = _resample_linear(raw_tts, tts.sample_rate, 16000)

    stt_tiny = WhisperCliSTT(binary=WHISPER_BIN, model_path=WHISPER_TINY, threads=4)
    text_tiny = await stt_tiny.transcribe(pcm_16k, sample_rate=16000, language="es")

    stt_base = WhisperCliSTT(binary=WHISPER_BIN, model_path=WHISPER_BASE, threads=4)
    text_base = await stt_base.transcribe(pcm_16k, sample_rate=16000, language="es")

    print(
        f"VOICE_BENCHMARK: piper_ms={tts.last_latency_ms} | "
        f"whisper_tiny_ms={stt_tiny.last_latency_ms} text='{text_tiny}' | "
        f"whisper_base_ms={stt_base.last_latency_ms} text='{text_base}'"
    )
    assert "akis" in text_base.lower() or "medicamento" in text_base.lower() or "hora" in text_base.lower()

