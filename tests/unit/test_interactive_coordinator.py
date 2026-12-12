import asyncio
from pathlib import Path

from src.ai_local.service import LocalAIService
from src.ai_local.telemetry import SystemTelemetryReader
from src.biometrics.session import IdentitySessionManager
from src.cognitive.bridge import CognitiveContextBridge
from src.cognitive.orchestrator import ConversationOrchestrator
from src.cognitive.remote_tasks import RemoteTaskManager
from src.cognitive.router import QueryRouter
from src.core.events import BoundedEventBus, Event, EventPriority
from src.coordinator import AkisInteractiveCoordinator
from src.display.service import DisplayService
from src.interfaces.ai import AIRequest, AIResponse
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue
from src.odonato_client.sync import BiometricSyncService
from src.routines import ReminderService, RoutineManager


class _FakeLocalLLM:
    def active_device(self) -> str:
        return "cpu"

    async def generate(self, request: AIRequest) -> AIResponse:
        return AIResponse(text="Hola, estoy listo para ayudarte.", model="qwen2.5:1.5b", source="local")


class _FakeRemoteLLM:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s

    async def generate(self, request: AIRequest) -> AIResponse:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return AIResponse(text="Respuesta remota", model="gemma3", source="odonato")

    async def embed_text(self, text: str) -> list[float]:
        return []


class _FakeRemoteBio:
    async def fetch_biometric_snapshot(self) -> dict:
        return {"users": [], "user_face_encodings": []}

    async def send_outbox_event(self, event: dict) -> None:
        return None


async def test_interactive_coordinator_handles_text_and_voice_event(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=32)
    display = DisplayService()

    z0 = tmp_path / "thermal_zone0"
    z0.mkdir()
    (z0 / "type").write_text("soc-thermal\n", encoding="utf-8")
    (z0 / "temp").write_text("40000\n", encoding="utf-8")
    mem = tmp_path / "meminfo"
    mem.write_text("MemAvailable: 3000000 kB\n", encoding="utf-8")

    local_ai = LocalAIService(
        llm_client=_FakeLocalLLM(),
        telemetry=SystemTelemetryReader(thermal_root=tmp_path, meminfo_path=mem),
    )
    orch = ConversationOrchestrator(
        router=QueryRouter(),
        local_ai=local_ai,
        cognitive_bridge=CognitiveContextBridge(cache=cache, outbox=outbox),
        remote_tasks=RemoteTaskManager(_FakeRemoteLLM(), bus=bus),
    )
    coord = AkisInteractiveCoordinator(
        bus=bus,
        orchestrator=orch,
        display=display,
        sessions=IdentitySessionManager(cache=cache),
        cache=cache,
        sync_svc=BiometricSyncService(remote=_FakeRemoteBio(), cache=cache, outbox=outbox),
        routines=RoutineManager(),
        reminders=ReminderService(cache=cache),
    )

    await bus.start()
    await display.start()
    await coord.start()

    try:
        resp = await coord.handle_user_text("Hola Akis", speak=False)
        assert resp["source"] == "local"
        assert "listo" in resp["reply"]

        await bus.publish(Event(topic="VOICE_TRANSCRIBED", payload={"text": "Buenos días"}, priority=EventPriority.HIGH))
        await asyncio.sleep(0.1)
        assert display.frames_rendered >= 4
    finally:
        await coord.stop()
        await display.stop()
        await bus.stop()
        await cache.close()


async def test_pending_questions_badge_and_query_listing(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=32)
    display = DisplayService()

    z0 = tmp_path / "thermal_zone0"
    z0.mkdir()
    (z0 / "type").write_text("soc-thermal\n", encoding="utf-8")
    (z0 / "temp").write_text("40000\n", encoding="utf-8")
    mem = tmp_path / "meminfo"
    mem.write_text("MemAvailable: 3000000 kB\n", encoding="utf-8")

    local_ai = LocalAIService(
        llm_client=_FakeLocalLLM(),
        telemetry=SystemTelemetryReader(thermal_root=tmp_path, meminfo_path=mem),
    )
    orch = ConversationOrchestrator(
        router=QueryRouter(),
        local_ai=local_ai,
        cognitive_bridge=CognitiveContextBridge(cache=cache, outbox=outbox),
        remote_tasks=RemoteTaskManager(_FakeRemoteLLM(delay_s=0.25), bus=bus),
    )
    coord = AkisInteractiveCoordinator(
        bus=bus,
        orchestrator=orch,
        display=display,
        sessions=IdentitySessionManager(cache=cache),
        cache=cache,
        sync_svc=BiometricSyncService(remote=_FakeRemoteBio(), cache=cache, outbox=outbox),
        routines=RoutineManager(),
        reminders=ReminderService(cache=cache),
    )

    await bus.start()
    await display.start()
    await coord.start()

    try:
        res = await coord.handle_user_text("Robot, consulta a Odonato sobre la presión arterial", speak=False)
        assert res["source"] == "delegated_async"
        assert display._last_state.pending_queries == 1

        list_res = await coord.handle_user_text("¿Cuáles fueron las preguntas pendientes?", speak=False)
        assert "1 pregunta en búsqueda" in list_res["reply"]
        assert "presión arterial" in list_res["reply"]

        await asyncio.sleep(0.30)
        assert orch.remote_tasks.pending_count() == 0
        assert display._last_state.pending_queries == 0
    finally:
        await coord.stop()
        await display.stop()
        await bus.stop()
        await cache.close()
