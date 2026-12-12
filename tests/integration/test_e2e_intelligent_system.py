"""Prueba de integración end-to-end del sistema inteligente (Fases 1-10) sin robótica física."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

from src.ai_local.service import LocalAIService
from src.ai_local.telemetry import SystemTelemetryReader
from src.biometrics.matcher import BiometricMatcher
from src.biometrics.models import StoredIdentity
from src.biometrics.session import IdentitySessionManager
from src.camera.frame_buffer import LatestFrameBuffer
from src.cognitive.bridge import CognitiveContextBridge
from src.cognitive.orchestrator import ConversationOrchestrator
from src.cognitive.remote_tasks import RemoteTaskManager
from src.cognitive.router import QueryRouter
from src.core.events import BoundedEventBus
from src.core.health import HealthRegistry
from src.core.tasks import ServiceSupervisor
from src.display.service import DisplayService
from src.interfaces.ai import AIRequest, AIResponse
from src.interfaces.biometrics import EmbeddingRecord, IdentityState
from src.interfaces.camera import FramePacket
from src.interfaces.display import DisplayMode, DisplayState
from src.interfaces.robotics import NullRoboticsController, SafetyState
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue
from src.odonato_client.sync import BiometricSyncService
from src.routines.reminders import ReminderItem, ReminderService


def _unit_vec(seed: int) -> tuple[float, ...]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=128).astype(np.float32)
    return tuple(float(x) for x in (v / np.linalg.norm(v)))


class _StubLocalLLM:
    def active_device(self) -> str:
        return "cpu"

    async def generate(self, request: AIRequest) -> AIResponse:
        return AIResponse(text="Hola Elena, aquí estoy para ayudarte.", model="qwen2.5:1.5b", source="local")


class _StubRemoteLLM:
    async def generate(self, request: AIRequest) -> AIResponse:
        await asyncio.sleep(0.02)
        return AIResponse(text="Respuesta completa de Odonato.", model="gemma3:4b-it-qat", source="odonato")

    async def embed_text(self, text: str) -> list[float]:
        return []


class _StubRemoteBiometric:
    def __init__(self, vec: tuple[float, ...]) -> None:
        self.online = True
        self.vec = list(vec)

    async def fetch_biometric_snapshot(self) -> dict:
        if not self.online:
            raise ConnectionError("offline")
        return {
            "users": [
                {"id": "u-elena", "display_name": "Elena", "role": "user", "is_active": True, "face_embedding": self.vec}
            ],
            "user_face_encodings": [],
        }

    async def send_outbox_event(self, event: dict) -> None:
        if not self.online:
            raise ConnectionError("offline")


async def test_e2e_intelligent_system_online_offline_and_recovery(tmp_path: Path) -> None:
    vec = _unit_vec(101)
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=64)
    health = HealthRegistry()
    supervisor = ServiceSupervisor()
    display = DisplayService()
    robotics = NullRoboticsController()

    remote_bio = _StubRemoteBiometric(vec)
    sync = BiometricSyncService(remote=remote_bio, cache=cache, outbox=outbox)

    z0 = tmp_path / "thermal_zone0"
    z0.mkdir()
    (z0 / "type").write_text("soc-thermal\n", encoding="utf-8")
    (z0 / "temp").write_text("41000\n", encoding="utf-8")
    mem = tmp_path / "meminfo"
    mem.write_text("MemAvailable: 3500000 kB\n", encoding="utf-8")
    local_ai = LocalAIService(
        llm_client=_StubLocalLLM(),
        telemetry=SystemTelemetryReader(thermal_root=tmp_path, meminfo_path=mem),
    )

    supervisor.register(display)
    health.register("display", display.health_check)
    health.register("biometric_sync", sync.health_check)
    health.register("local_ai", local_ai.health_check)

    await bus.start()
    await supervisor.start_all()
    assert await robotics.connect() is True

    try:
        # 1. Sync inicial y reconstrucción de galería
        await sync.sync_once()
        gallery = await cache.load_active_gallery()
        assert len(gallery) == 1

        # 2. Captura simulada en buffer acotado
        cam_buf = LatestFrameBuffer(maxsize=2)
        cam_buf.push(FramePacket(frame_id=1, width=640, height=480, pixel_format="RGB", data=b"\x10" * (640 * 480 * 3)))
        assert cam_buf.get_latest() is not None

        # 3. Biometría 1:1 -> AUTHENTICATED + sesión
        matcher = BiometricMatcher()
        decision = matcher.verify(
            "u-elena",
            EmbeddingRecord(vector=vec, model_id="vladmandic-face-api", model_version="1.7.15", preprocessing_version="rgb-crop-v1"),
            gallery,
            quality_ok=True,
            liveness_verified=True,
        )
        assert decision.state == IdentityState.AUTHENTICATED
        sessions = IdentitySessionManager(cache=cache)
        sess = await sessions.apply_decision(decision)
        assert sess is not None

        # 4. Recordatorios offline + Conversación híbrida + Pantalla
        reminders = ReminderService(cache=cache)
        await reminders.sync_reminders([ReminderItem("r1", "u-elena", "medication", "Vitamina D", "1 cápsula", "10:00")])
        due = await reminders.check_due_reminders("u-elena", now=datetime(2026, 12, 10, 10, 5))
        assert len(due) == 1

        bridge = CognitiveContextBridge(cache=cache, outbox=outbox)
        orch = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=RemoteTaskManager(_StubRemoteLLM(), bus=bus),
        )
        turn = await orch.handle_user_turn("Hola Akis, buenos días", sess)
        assert turn.source == "local"

        await display.render(DisplayState(mode=DisplayMode.SPEAKING, user_label="Elena", subtitle=turn.immediate_text, odonato_online=True))
        assert display.frames_rendered >= 2

        # 5. Caída de Odonato -> outbox retiene y al reconectar se vacía
        remote_bio.online = False
        await outbox.enqueue("biometric_access_log", {"person_id": "u-elena", "status": "AUTHENTICATED", "score": 0.99})
        remote_bio.online = True
        res = await sync.sync_once()
        assert res["outbox_flushed"] == 1

        telem = await robotics.read_telemetry()
        assert telem.safety_state == SafetyState.SAFE_IDLE
        assert (await health.evaluate_all())["status"] == "healthy"
    finally:
        await robotics.disconnect()
        await supervisor.stop_all()
        await bus.stop()
        await cache.close()

