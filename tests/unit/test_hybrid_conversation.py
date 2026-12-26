import asyncio
from pathlib import Path

from src.ai_local.service import LocalAIService
from src.ai_local.telemetry import SystemTelemetryReader
from src.cognitive.bridge import CognitiveContextBridge
from src.cognitive.orchestrator import ConversationOrchestrator
from src.cognitive.remote_tasks import RemoteTaskManager, RemoteTaskState
from src.cognitive.router import QueryRouter, RouteTarget
from src.core.events import BoundedEventBus, Event
from src.interfaces.ai import AIRequest, AIResponse
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue


class _FakeLocalLLM:
    def active_device(self) -> str:
        return "cpu"

    async def generate(self, request: AIRequest) -> AIResponse:
        return AIResponse(text="Respuesta local inmediata.", model="qwen2.5:1.5b", source="local", latency_ms=10.0)


class _FakeRemoteLLM:
    def __init__(self, delay_s: float = 0.15, fail: bool = False) -> None:
        self.delay_s = delay_s
        self.fail = fail

    async def generate(self, request: AIRequest) -> AIResponse:
        await asyncio.sleep(self.delay_s)
        if self.fail:
            raise ConnectionError("odonato offline")
        return AIResponse(text="Respuesta extendida desde Odonato.", model="gemma3:4b-it-qat", source="odonato")

    async def embed_text(self, text: str) -> list[float]:
        return []


def test_query_router_classification() -> None:
    router = QueryRouter()
    # Incluso preguntas largas por defecto van al motor local
    assert router.classify("Hola robot buenos días, por favor dime cómo estás hoy y qué hora es").target == RouteTarget.LOCAL_IMMEDIATE
    assert router.classify("Necesito más información sobre esto").target == RouteTarget.SUGGEST_REMOTE
    assert router.classify("Consulta a Odonato sobre la presión arterial").target == RouteTarget.REMOTE_ASYNC


async def test_local_first_suggestion_confirmation_and_failure_resilience(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=32)
    completed: list[Event] = []
    failed: list[Event] = []

    bus.subscribe("REMOTE_QUERY_COMPLETED", lambda ev: completed.append(ev))
    bus.subscribe("REMOTE_QUERY_FAILED", lambda ev: failed.append(ev))
    await bus.start()

    try:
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
        bridge = CognitiveContextBridge(cache=cache, outbox=outbox)

        # 1. Flujo local -> usuario pide más info -> robot sugiere -> usuario confirma -> Odonato asíncrono
        remote_mgr = RemoteTaskManager(_FakeRemoteLLM(delay_s=0.12, fail=False), bus=bus)
        orch = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=remote_mgr,
            is_odonato_online_fn=lambda: True,
        )

        r1 = await orch.handle_user_turn("¿Qué es la vitamina D?", None)
        assert r1.source == "local"

        r2 = await orch.handle_user_turn("Necesito más información", None)
        assert r2.source == "local"
        assert "Odonato" in r2.immediate_text
        assert orch.awaiting_remote_confirmation is True

        r3 = await orch.handle_user_turn("Sí, por favor", None)
        assert r3.source == "delegated_async"
        assert r3.remote_task_id is not None
        assert "vitamina D" in remote_mgr.records[r3.remote_task_id].prompt

        # Mientras Odonato procesa, el robot sigue respondiendo localmente
        r_local = await orch.handle_user_turn("Hola, qué hora es", None)
        assert r_local.source == "local"

        await asyncio.sleep(0.20)
        assert len(completed) == 1

        # 2. Si Odonato está desconectado, no promete búsqueda remota
        orch_offline = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=remote_mgr,
            is_odonato_online_fn=lambda: False,
        )
        r_off = await orch_offline.handle_user_turn("Necesito más información", None)
        assert r_off.source == "local"
        assert "no tengo conexión" in r_off.immediate_text.lower()
        assert orch_offline.awaiting_remote_confirmation is False

        # 3. Caída de red durante ejecución remota -> REMOTE_QUERY_FAILED sin bloquear
        fail_mgr = RemoteTaskManager(_FakeRemoteLLM(delay_s=0.02, fail=True), bus=bus)
        orch_fail = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=fail_mgr,
            is_odonato_online_fn=lambda: True,
        )
        res_fail_deleg = await orch_fail.handle_user_turn("Consulta a Odonato sobre caminatas", None)
        await asyncio.sleep(0.08)
        assert len(failed) == 1
        assert fail_mgr.records[res_fail_deleg.remote_task_id].state == RemoteTaskState.FAILED  # type: ignore[index]
    finally:
        await bus.stop()
        await cache.close()


async def test_prefer_remote_when_online_with_automatic_local_fallback(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache2.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=16)
    await bus.start()

    try:
        mem = tmp_path / "meminfo"
        mem.write_text("MemAvailable: 3000000 kB\n", encoding="utf-8")
        local_ai = LocalAIService(
            llm_client=_FakeLocalLLM(),
            telemetry=SystemTelemetryReader(thermal_root=tmp_path, meminfo_path=mem),
        )
        bridge = CognitiveContextBridge(cache=cache, outbox=outbox)

        # 1. Odonato en línea -> responde directo desde Odonato sin pedir confirmación ni feedback
        online_mgr = RemoteTaskManager(_FakeRemoteLLM(delay_s=0.01, fail=False), bus=bus)
        orch_online = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=online_mgr,
            is_odonato_online_fn=lambda: True,
            prefer_remote_when_online=True,
        )
        res_online = await orch_online.handle_user_turn("Explícame qué es una neurona", session=None)
        assert res_online.source == "odonato"
        assert res_online.immediate_text == "Respuesta extendida desde Odonato."
        assert res_online.ask_feedback is False

        # 2. Odonato falla o cae -> respaldo automático en motor local sin dejar mudo al robot
        failing_mgr = RemoteTaskManager(_FakeRemoteLLM(delay_s=0.01, fail=True), bus=bus)
        orch_fallback = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=failing_mgr,
            is_odonato_online_fn=lambda: True,
            prefer_remote_when_online=True,
        )
        res_fb = await orch_fallback.handle_user_turn("Explícame qué es una neurona", session=None)
        assert res_fb.source == "local"
        assert res_fb.immediate_text == "Respuesta local inmediata."
    finally:
        await bus.stop()
