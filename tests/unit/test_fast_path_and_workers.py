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
    assert fp.try_respond("Hola robot", user_name="Iván", is_odonato_online=False) == "¡Hola, Iván! Qué gusto saludarte. ¿Cómo va tu día?"
    assert fp.try_respond("Hola robot", user_name="Iván", is_odonato_online=True) is None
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


def test_turn_manager_preserves_pre_roll_chunks() -> None:
    from src.audio.turn_manager import VoiceTurnManager

    tm = VoiceTurnManager(sample_rate=16000, silence_timeout_s=0.06, min_speech_s=0.03, pre_roll_chunks=2)
    pre1 = b"\x01\x00" * 480
    pre2 = b"\x02\x00" * 480
    speech = b"\x03\x00" * 480
    silence = b"\x00\x00" * 480

    assert tm.feed_chunk(pre1, False).started_listening is False
    assert tm.feed_chunk(pre2, False).started_listening is False
    act = tm.feed_chunk(speech, True)
    assert act.started_listening is True

    tm.feed_chunk(silence, False, chunk_duration_s=0.03)
    done = tm.feed_chunk(silence, False, chunk_duration_s=0.03)
    assert done.completed_utterance is not None
    assert done.completed_utterance.startswith(pre1 + pre2 + speech)


def test_voice_pipeline_silence_mode_and_robot_wakeup() -> None:
    import time
    from src.audio.capture import AlsaAudioCapture
    from src.audio.turn_manager import VoiceTurnManager
    from src.audio.vad import EnergyVAD
    from src.core.events import BoundedEventBus
    from src.speech.pipeline import VoicePipelineService

    pipe = VoicePipelineService(
        capture=AsyncMock(),
        vad=EnergyVAD(),
        turns=VoiceTurnManager(),
        stt=AsyncMock(),
        tts=AsyncMock(),
        bus=BoundedEventBus(),
        wake_word="robot",
        followup_window_s=20.0,
    )
    pipe._muted_until = time.monotonic() + 15.0
    assert pipe.is_muted() is True
    assert pipe._matches_wake_word("sí claro") is False
    assert pipe._matches_wake_word("robot qué hora es") is True


@pytest.mark.asyncio
async def test_last_user_query_not_overwritten_by_fast_path() -> None:
    from src.interfaces.ai import AIResponse

    local_ai = AsyncMock()
    local_ai.generate_with_fallback.return_value = AIResponse(
        text="Aquí tienes cinco ideas.", model="rkllm", source="local", latency_ms=5.0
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
    orch = ConversationOrchestrator(
        router=QueryRouter(),
        local_ai=local_ai,
        cognitive_bridge=bridge,
        remote_tasks=AsyncMock(),
    )
    sess = ActiveSession(
        person_id="u1", display_name="Iván", role="admin", state=IdentityState.KNOWN, expires_at=9999999999.0
    )
    await orch.handle_user_turn("5 ideas para cocinar mañana", sess)
    assert orch.last_user_query == "5 ideas para cocinar mañana"
    await orch.handle_user_turn("qué hora es", sess)
    assert orch.last_user_query == "5 ideas para cocinar mañana"


def test_silero_vad_falls_back_when_model_missing(tmp_path: Path) -> None:
    import numpy as np
    from src.audio.silero_vad import SileroVAD
    from src.audio.vad import EnergyVAD

    vad = SileroVAD(model_path=tmp_path / "missing.onnx", fallback_vad=EnergyVAD(rms_threshold=400.0))
    loud = np.full(480, 1200, dtype=np.int16).tobytes()
    quiet = np.full(480, 10, dtype=np.int16).tobytes()
    assert vad.is_speech(loud, 16000) is True
    assert vad.is_speech(quiet, 16000) is False
    vad.close()


@pytest.mark.asyncio
async def test_odonato_clients_start_safely_when_db_offline() -> None:
    from src.cognitive.odonato_memory import OdonatoCognitiveClient
    from src.odonato_client.client import OdonatoBiometricClient

    bio = OdonatoBiometricClient(api_url="http://127.0.0.1:1", db_dsn="postgresql://user:pass@127.0.0.1:1/db", timeout_s=1.0)
    cog = OdonatoCognitiveClient(db_dsn="postgresql://user:pass@127.0.0.1:1/db", timeout_s=1.0)
    await bio.start()
    await cog.start()
    assert bio._pool is None
    assert cog._pool is None
    await bio.stop()
    await cog.stop()


def test_date_variants_and_context_builder_include_real_datetime() -> None:
    from src.cognitive.context_builder import ContextBuilder
    from src.interfaces.odonato import CognitiveContext

    fixed = datetime(2026, 12, 13, 21, 18)
    fp = FastPathResponder(now_fn=lambda: fixed)
    assert fp.try_respond("¿Qué día estamos hoy?") == "Hoy es domingo 13 de diciembre de 2026."
    assert fp.try_respond("¿Qué día es mañana?") == "Mañana es lunes 14 de diciembre de 2026."
    assert fp.try_respond("¿Qué día fue ayer?") == "Ayer fue sábado 12 de diciembre de 2026."
    assert fp.try_respond("Dime la fecha") == "Hoy es domingo 13 de diciembre de 2026."
    assert "domingo 13 de diciembre de 2026" in (fp.try_respond("¿Qué día y hora es?") or "")

    cb = ContextBuilder(now_fn=lambda: fixed)
    prompt = cb.build_system_prompt(CognitiveContext(person_id="guest"))
    assert "domingo 13 de diciembre de 2026, 21:18" in prompt



def test_specific_calendar_date_handles_whisper_variants_and_skips_reminders() -> None:
    fixed = datetime(2026, 12, 22, 22, 50)
    fp = FastPathResponder(now_fn=lambda: fixed)
    assert fp.try_respond("robot que dia cae el 31 de diciembre de 2026") == "El 31 de diciembre de 2026 cae jueves."
    assert fp.try_respond("y el 8 de enero de 2027 que dia cae") == "El 8 de enero de 2027 cae viernes."
    assert fp.try_respond("robot que diaca el 8 de enero de 2027") == "El 8 de enero de 2027 cae viernes."
    assert fp.try_respond("Pobot, qué dirá cae el 8 de enero de 2027.") == "El 8 de enero de 2027 cae viernes."
    assert fp.try_respond("Recuerda que el 8 de enero de 2027 tengo cita médica") is None


@pytest.mark.asyncio
async def test_orchestrator_streams_odonato_sentences() -> None:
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
    bridge.cache.get_feedback_summary = AsyncMock(return_value={"recent": []})

    class FakeRemoteAI:
        async def generate_stream(self, _req):
            for tok in ("Hola ", "Iván. ", "¿Cómo ", "estás ", "hoy?"):
                yield tok

    remote_tasks = AsyncMock()
    remote_tasks.remote_ai = FakeRemoteAI()

    orch = ConversationOrchestrator(
        router=QueryRouter(),
        local_ai=local_ai,
        cognitive_bridge=bridge,
        remote_tasks=remote_tasks,
        is_odonato_online_fn=lambda: True,
        prefer_remote_when_online=True,
    )
    sess = ActiveSession(
        person_id="u1",
        display_name="Iván",
        role="user",
        state=IdentityState.KNOWN,
        expires_at=datetime.now(tz=None).replace(year=2030),
    )
    spoken = []

    async def _on_sentence(s: str) -> None:
        spoken.append(s)

    res = await orch.handle_user_turn("Cuéntame algo breve", sess, on_sentence=_on_sentence)
    assert res.source == "odonato"
    assert spoken == ["Hola Iván.", "¿Cómo estás hoy?"]
    assert res.immediate_text == "Hola Iván. ¿Cómo estás hoy?"


def test_step2_turn_manager_timeout_and_chilean_prompt() -> None:
    from src.audio.turn_manager import VoiceTurnManager
    from src.cognitive.context_builder import ContextBuilder
    from src.interfaces.odonato import CognitiveContext

    tm = VoiceTurnManager()
    assert tm.silence_timeout_s == 0.50

    cb = ContextBuilder()
    prompt = cb.build_system_prompt(CognitiveContext(person_id="u1"), user_name="Iván")
    assert "español de Chile" in prompt
    assert "1 o 2 oraciones" in prompt
    assert "sin listas" in prompt


@pytest.mark.asyncio
async def test_step3_coordinator_vision_pause_and_wake() -> None:
    from src.coordinator import AkisInteractiveCoordinator
    from src.core.events import BoundedEventBus, Event
    from src.interfaces.display import DisplayMode

    coord = AkisInteractiveCoordinator(
        bus=BoundedEventBus(),
        orchestrator=MagicMock(),
        display=AsyncMock(),
        sessions=MagicMock(),
        cache=AsyncMock(),
        sync_svc=MagicMock(),
        routines=MagicMock(),
        reminders=MagicMock(),
    )
    assert coord.vision_interval_s >= 15.0
    assert not coord._is_vision_paused()
    coord._last_display_mode = DisplayMode.THINKING
    assert coord._is_vision_paused()
    coord._last_display_mode = DisplayMode.SPEAKING
    assert coord._is_vision_paused()
    coord._last_display_mode = DisplayMode.IDLE
    assert not coord._is_vision_paused()

    coord._vision_wake_event.clear()
    await coord._on_voice_listening(Event(topic="VOICE_LISTENING"))
    assert coord._vision_wake_event.is_set()
