"""Benchmark real de IA local (Ollama qwen2.5:1.5b + whisper_rknn encoder + térmicas) en Radxa."""

from pathlib import Path
import time

import numpy as np
import pytest

from src.ai_local.ollama_local import LocalOllamaClient
from src.ai_local.telemetry import SystemTelemetryReader
from src.interfaces.ai import AIRequest

WHISPER_ENC_RKNN = Path("/home/radxa/robot/models/whisper_rknn/encoder.rknn")


@pytest.mark.skipif(not Path("/usr/local/bin/ollama").exists(), reason="Requiere Radxa con Ollama local")
async def test_radxa_local_ollama_and_thermals() -> None:
    tel = SystemTelemetryReader()
    before = tel.read()

    client = LocalOllamaClient(base_url="http://127.0.0.1:11434", model="qwen2.5:1.5b", timeout_s=30.0)
    await client.start()
    try:
        assert await client.health() is True
        resp = await client.generate(
            AIRequest(
                system_prompt="Responde en español en máximo 12 palabras.",
                prompt="Saluda brevemente a un adulto mayor.",
            )
        )
    finally:
        await client.stop()

    after = tel.read()
    print(
        f"OLLAMA_LOCAL_BENCHMARK: latency_ms={resp.latency_ms} | "
        f"temp_before={before.max_temp_c}C | temp_after={after.max_temp_c}C | "
        f"mem_avail_mb={after.mem_available_mb} | reply='{resp.text}'"
    )
    assert len(resp.text) > 0


@pytest.mark.skipif(not WHISPER_ENC_RKNN.exists(), reason="Requiere whisper_rknn/encoder.rknn en Radxa")
def test_radxa_whisper_encoder_rknn_npu() -> None:
    rknnlite = pytest.importorskip("rknnlite.api")
    RKNNLite = rknnlite.RKNNLite

    rknn = RKNNLite()
    assert rknn.load_rknn(str(WHISPER_ENC_RKNN)) == 0
    assert rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
    try:
        mel = np.zeros((1, 80, 3000), dtype=np.float32)
        t0 = time.perf_counter()
        outs = rknn.inference(inputs=[mel])
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert outs and len(outs) >= 1
        print(f"WHISPER_ENCODER_RKNN_NPU_MS: {ms} | out_shape={outs[0].shape}")
    finally:
        rknn.release()

