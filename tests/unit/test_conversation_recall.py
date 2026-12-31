from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from src.biometrics.session import ActiveSession
from src.cognitive.bridge import CognitiveContextBridge
from src.cognitive.orchestrator import ConversationOrchestrator
from src.cognitive.recall import ConversationRecallManager
from src.cognitive.router import QueryRouter
from src.interfaces.ai import AIResponse
from src.interfaces.biometrics import IdentityState
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue


async def _setup_db(tmp_path: Path) -> tuple[AkisCacheDB, CognitiveContextBridge]:
    cache = AkisCacheDB(db_path=tmp_path / "recall.db")
    await cache.initialize()
    await cache.upsert_users(
        [
            {"id": "u1", "display_name": "Iván", "role": "admin", "is_active": True},
            {"id": "u2", "display_name": "María", "role": "elder", "is_active": True},
        ]
    )
    await cache.upsert_cognitive_profiles(
        [
            {"user_id": "u1", "auto_memory_consent": True, "is_learning_paused": False},
            {"user_id": "u2", "auto_memory_consent": True, "is_learning_paused": False},
        ]
    )
    outbox = LocalOutboxQueue(cache)
    bridge = CognitiveContextBridge(cache=cache, outbox=outbox)
    return cache, bridge


@pytest.mark.asyncio
async def test_recall_yesterday_list_and_ordinal_or_topic_selection(tmp_path: Path) -> None:
    cache, bridge = await _setup_db(tmp_path)
    try:
        now = datetime.now(timezone.utc).replace(hour=17, minute=0, second=0, microsecond=0)
        yesterday = now - timedelta(days=1)
        sess_u1 = ActiveSession(person_id="u1", display_name="Iván", role="admin", state=IdentityState.AUTHENTICATED, expires_at=datetime.now(timezone.utc) + timedelta(minutes=5))
        sess_u2 = ActiveSession(person_id="u2", display_name="María", role="elder", state=IdentityState.AUTHENTICATED, expires_at=datetime.now(timezone.utc) + timedelta(minutes=5))

        await bridge.record_memory(
            sess_u1,
            "Tema: cita con el médico. Resumen: Control el viernes a las diez.",
            consent_granted=True,
            metadata={"kind": "conversation", "topic": "cita con el médico", "summary": "Control el viernes a las diez."},
            created_at=yesterday,
        )
        await bridge.record_memory(
            sess_u1,
            "Tema: diferencia entre Wi-Fi y Ethernet. Resumen: Ethernet usa cable y es más estable.",
            consent_granted=True,
            metadata={"kind": "conversation", "topic": "diferencia entre Wi-Fi y Ethernet", "summary": "Ethernet usa cable y es más estable."},
            created_at=yesterday + timedelta(minutes=10),
        )
        await bridge.record_memory(
            sess_u2,
            "Tema: secreto de María. Resumen: Solo para María.",
            consent_granted=True,
            metadata={"kind": "conversation", "topic": "secreto de María", "summary": "Solo para María."},
            created_at=yesterday,
        )

        recall = ConversationRecallManager(bridge, now_fn=lambda: now)
        orch = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=AsyncMock(),
            cognitive_bridge=bridge,
            remote_tasks=AsyncMock(),
            recall=recall,
        )

        # 1. Consulta por ayer -> lista breve sin IDs y sin fuga de u2
        r1 = await orch.handle_user_turn("Robot, ¿de qué hablamos ayer?", sess_u1)
        assert "2 temas de ayer" in r1.immediate_text
        assert "María" not in r1.immediate_text
        assert "mem-" not in r1.immediate_text

        # 2. Selección por tema
        r2 = await orch.handle_user_turn("lo del médico", sess_u1)
        assert "Control el viernes a las diez" in r2.immediate_text
        assert recall.pending_options == []

        # 3. Nueva consulta y selección ordinal ("la primera")
        await orch.handle_user_turn("¿te acuerdas de qué hablamos ayer?", sess_u1)
        r3 = await orch.handle_user_turn("la primera", sess_u1)
        assert "Ethernet usa cable" in r3.immediate_text
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_recall_no_results_broaden_and_cancel_and_auto_save(tmp_path: Path) -> None:
    cache, bridge = await _setup_db(tmp_path)
    try:
        now = datetime.now(timezone.utc).replace(hour=17, minute=0, second=0, microsecond=0)
        sess = ActiveSession(person_id="u1", display_name="Iván", role="admin", state=IdentityState.AUTHENTICATED, expires_at=datetime.now(timezone.utc) + timedelta(minutes=5))

        local_ai = AsyncMock()
        local_ai.generate_with_fallback.return_value = AIResponse(
            text="El agua es H2O.", model="rkllm", source="local", latency_ms=5.0
        )
        recall = ConversationRecallManager(bridge, now_fn=lambda: now)
        orch = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=AsyncMock(),
            recall=recall,
        )

        # Se guarda automáticamente un turno sustantivo de hoy
        await orch.handle_user_turn("¿Qué es el H2O?", sess)

        # Ayer no hubo charlas -> ofrece ampliar
        r_empty = await orch.handle_user_turn("¿qué hablamos ayer?", sess)
        assert "No tengo conversaciones guardadas de ayer" in r_empty.immediate_text
        assert recall.awaiting_broaden_search is True

        # Acepta ampliar -> encuentra la charla de hoy
        r_broad = await orch.handle_user_turn("Sí", sess)
        assert "El agua es H2O" in r_broad.immediate_text

        # Consulta "hace un rato" dentro del día actual filtrando por tema
        await bridge.record_memory(
            sess,
            "Tema: qué cocinar mañana. Resumen: Preparamos cazuela de pollo.",
            consent_granted=True,
            metadata={"kind": "conversation", "topic": "qué cocinar mañana", "summary": "Preparamos cazuela de pollo."},
            created_at=now - timedelta(hours=1),
        )
        r_rato = await orch.handle_user_turn(
            "Robot, hace un rato estábamos hablando algo de qué cocinar mañana, ¿qué era?", sess
        )
        assert "cazuela de pollo" in r_rato.immediate_text
        r_moment = await orch.handle_user_turn("¿Qué hablamos hace un momento?", sess)
        assert "de hoy" in r_moment.immediate_text
        assert "qué cocinar mañana" in r_moment.immediate_text
    finally:
        await cache.close()
