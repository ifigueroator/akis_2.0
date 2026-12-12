from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.biometrics.session import ActiveSession
from src.cognitive.fast_path import FastPathResponder
from src.cognitive.orchestrator import ConversationOrchestrator
from src.cognitive.router import QueryRouter
from src.interfaces.biometrics import IdentityState
from src.speech.stt_rknn import HybridWhisperRknnSTT


def test_fast_path_time_date_greeting_and_fallthrough() -> None:
    fixed = datetime(2026, 12, 11, 21, 5)
    fp = FastPathResponder(now_fn=lambda: fixed)

    assert fp.try_respond("¿Qué hora es?") == "Son las 21 horas con 5 minutos."
    assert fp.try_respond("¿Qué día es hoy?") == "Hoy es viernes 11 de diciembre de 2026."
    assert fp.try_respond("Hola robot", user_name="Iván") == "¡Hola, Iván! Estoy listo para ayudarte."
    assert fp.try_respond("¿Quién soy?", user_name="Iván") == "Eres Iván."
    assert "operativo" in (fp.try_respond("¿Cuál es tu estado?", is_odonato_online=False) or "")
    assert fp.try_respond("¿Qué es la matemática cuántica?") is None


@pytest.mark.asyncio
async def test_orchestrator_skips_llm_on_fast_path() -> None:
    fixed = datetime(2026, 12, 11, 9, 0)
    local_ai = AsyncMock()
    bridge = AsyncMock()
    bridge.resolve_context.return_value = AsyncMock(
        person_id="u1",
        preferred_tone="warm",
        verbosity_level=2,
        bio_summary="",
        facts=[],
        negative_guidelines=[],
        memories=[],
    )
    remote_tasks = AsyncMock()

    orch = ConversationOrchestrator(
        router=QueryRouter(),
        local_ai=local_ai,
        cognitive_bridge=bridge,
        remote_tasks=remote_tasks,
        fast_path=FastPathResponder(now_fn=lambda: fixed),
    )
    sess = ActiveSession(
        person_id="u1",
        display_name="Iván",
        state=IdentityState.AUTHENTICATED,
        role="admin",
        expires_at=9999999999.0,
    )
    res = await orch.handle_user_turn("dime la hora", sess)

    assert res.immediate_text == "Son las 9 en punto."
    assert res.source == "local"
    local_ai.generate_with_fallback.assert_not_called()


@pytest.mark.asyncio
async def test_hybrid_rknn_stt_falls_back_when_model_missing(tmp_path: Path) -> None:
    fallback = AsyncMock()
    fallback.transcribe.return_value = "hola robot"
    fallback.last_latency_ms = 123.0

    stt = HybridWhisperRknnSTT(model_dir=tmp_path / "missing", fallback_stt=fallback)
    out = await stt.transcribe(b"\x00\x01" * 100)

    assert out == "hola robot"
    fallback.transcribe.assert_awaited_once()


@pytest.mark.asyncio
async def test_orchestrator_streams_sentences_to_callback() -> None:
    async def _fake_stream(_req):
        for tok in ["Primera ", "frase lista. ", "Segunda ", "frase!"]:
            yield tok

    local_ai = AsyncMock()
    local_ai.stream_with_fallback = _fake_stream
    bridge = AsyncMock()
    bridge.resolve_context.return_value = AsyncMock(
        person_id="u1",
        preferred_tone="warm",
        verbosity_level=2,
        bio_summary="",
        facts=[],
        negative_guidelines=[],
        memories=[],
    )

    orch = ConversationOrchestrator(
        router=QueryRouter(),
        local_ai=local_ai,
        cognitive_bridge=bridge,
        remote_tasks=AsyncMock(),
    )
    sess = ActiveSession(
        person_id="u1",
        display_name="Iván",
        state=IdentityState.AUTHENTICATED,
        role="admin",
        expires_at=9999999999.0,
    )
    spoken: list[str] = []

    async def _on_sentence(s: str) -> None:
        spoken.append(s)

    res = await orch.handle_user_turn("cuéntame algo interesante", sess, on_sentence=_on_sentence)
    assert spoken == ["Primera frase lista.", "Segunda frase!"]
    assert res.immediate_text == "Primera frase lista. Segunda frase!"


def test_vad_speech_gate_filters_non_voice_signals() -> None:
    import numpy as np
    from src.audio.vad import EnergyVAD

    vad = EnergyVAD(rms_threshold=400.0)
    t = np.linspace(0.0, 0.3, int(16000 * 0.3), endpoint=False)
    voice_like = (np.sin(2.0 * np.pi * 1000.0 * t) * 4000.0).astype(np.int16).tobytes()
    low_rumble = (np.sin(2.0 * np.pi * 60.0 * t) * 4000.0).astype(np.int16).tobytes()

    assert vad.has_speech_content(voice_like, 16000) is True
    assert vad.has_speech_content(low_rumble, 16000) is False


@pytest.mark.asyncio
async def test_piper_ram_cache_returns_cached_pcm(tmp_path: Path) -> None:
    from src.speech.tts_piper import PiperTTS

    tts = PiperTTS(model_path=tmp_path / "missing.onnx", persistent=False)
    tts._pcm_cache["Hola"] = b"\x01\x02\x03\x04"

    pcm = await tts.synthesize_raw("Hola")
    assert pcm == b"\x01\x02\x03\x04"
    assert tts.last_latency_ms == 0.0


@pytest.mark.asyncio
async def test_rkllm_client_falls_back_when_missing(tmp_path: Path) -> None:
    from src.ai_local.rkllm_local import RkllmLocalClient
    from src.interfaces.ai import AIRequest, AIResponse

    fallback = AsyncMock()
    fallback.active_device = MagicMock(return_value="cpu")
    fallback.generate.return_value = AIResponse(text="ok cpu", model="ollama", source="local", latency_ms=5.0)

    client = RkllmLocalClient(
        model_path=tmp_path / "missing.rkllm",
        lib_path=tmp_path / "missing.so",
        fallback_client=fallback,
    )
    await client.start()
    assert client.active_device() == "cpu"
    resp = await client.generate(AIRequest(prompt="hola"))
    assert resp.text == "ok cpu"


def test_sanitize_tts_text_removes_spoken_symbols() -> None:
    from src.speech.tts_piper import sanitize_tts_text

    raw = "¡Hola! **¿Cómo estás?** - Item 1: (agua / H2O); listo..."
    cleaned = sanitize_tts_text(raw)
    assert "*" not in cleaned
    assert "¿" not in cleaned
    assert "¡" not in cleaned
    assert "(" not in cleaned
    assert ":" not in cleaned
    assert "/" not in cleaned
    assert "H2O" in cleaned


@pytest.mark.asyncio
async def test_orchestrator_feedback_yes_and_no_to_odonato() -> None:
    from src.interfaces.ai import AIResponse

    local_ai = AsyncMock()
    local_ai.generate_with_fallback.return_value = AIResponse(
        text="Wi-Fi es inalámbrico y Ethernet es por cable.",
        model="rkllm",
        source="local",
        latency_ms=10.0,
    )
    bridge = AsyncMock()
    bridge.resolve_context.return_value = AsyncMock(
        person_id="u1",
        preferred_tone="warm",
        verbosity_level=2,
        bio_summary="",
        facts=[],
        negative_guidelines=[],
        memories=[],
    )
    remote_tasks = AsyncMock()
    remote_tasks.submit.return_value = "task-99"

    orch = ConversationOrchestrator(
        router=QueryRouter(),
        local_ai=local_ai,
        cognitive_bridge=bridge,
        remote_tasks=remote_tasks,
    )
    sess = ActiveSession(
        person_id="u1",
        display_name="Iván",
        state=IdentityState.AUTHENTICATED,
        role="admin",
        expires_at=9999999999.0,
    )

    r1 = await orch.handle_user_turn("Robot, diferencia entre Wi-Fi y Ethernet", sess)
    assert r1.ask_feedback is True
    assert orch.awaiting_response_feedback is True

    # Si dice "no", pregunta si busca más información en Odonato
    r2 = await orch.handle_user_turn("No", sess)
    assert "Odonato" in r2.immediate_text
    assert orch.awaiting_remote_confirmation is True

    # Si confirma "sí", delega a Odonato
    r3 = await orch.handle_user_turn("Sí", sess)
    assert r3.source == "delegated_async"
    assert r3.remote_task_id == "task-99"

    # Nuevo turno y dice "sí" al feedback -> queda atento
    await orch.handle_user_turn("Qué es el sol", sess)
    r4 = await orch.handle_user_turn("Sí", sess)
    assert "próxima pregunta" in r4.immediate_text
    assert orch.awaiting_response_feedback is False

