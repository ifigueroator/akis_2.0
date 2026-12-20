from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
import pytest
import aiosqlite

from src.biometrics.session import ActiveSession, IdentitySessionManager
from src.cognitive.bridge import CognitiveContextBridge
from src.cognitive.orchestrator import ConversationOrchestrator
from src.cognitive.recall import ConversationRecallManager
from src.cognitive.remote_tasks import RemoteTaskManager
from src.cognitive.router import QueryRouter
from src.coordinator import AkisInteractiveCoordinator
from src.core.errors import SecurityBoundaryError
from src.core.events import BoundedEventBus, Event
from src.core.http_api import create_akis_http_app
from src.display import DisplayService
from src.interfaces.ai import AIResponse
from src.interfaces.biometrics import IdentityState
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue
from src.odonato_client.client import OdonatoBiometricClient
from src.odonato_client.sync import BiometricSyncService
from src.routines import ReminderItem, ReminderService, RoutineManager


class _FakeLocalAI:
    async def generate_with_fallback(self, req):
        return AIResponse(text="Respuesta local", model="qwen", source="local", latency_ms=1.0)

    async def stream_with_fallback(self, req):
        yield "Respuesta local."


class _FakeRemoteAI:
    async def generate(self, req):
        return AIResponse(text="Detalle remoto privado", model="gemma", source="odonato", latency_ms=5.0)


@pytest.mark.asyncio
async def test_regression_1_session_switch_and_expiry_isolates_history_pending_and_late_remote(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "reg1.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=16)
    display = DisplayService()
    await bus.start()
    await display.start()

    try:
        await cache.upsert_users(
            [
                {"id": "u-alice", "display_name": "Alice", "role": "user", "is_active": True},
                {"id": "u-bob", "display_name": "Bob", "role": "user", "is_active": True},
            ]
        )
        await cache.upsert_cognitive_profiles(
            [
                {"user_id": "u-alice", "auto_memory_consent": True, "is_learning_paused": False},
                {"user_id": "u-bob", "auto_memory_consent": True, "is_learning_paused": False},
            ]
        )
        bridge = CognitiveContextBridge(cache=cache, outbox=outbox)
        now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
        sess_alice_auth = ActiveSession("u-alice", "Alice", "user", IdentityState.AUTHENTICATED, now + timedelta(minutes=5))
        sess_alice_known = ActiveSession("u-alice", "Alice", "user", IdentityState.KNOWN, now + timedelta(minutes=5))
        sess_bob_auth = ActiveSession("u-bob", "Bob", "user", IdentityState.AUTHENTICATED, now + timedelta(minutes=5))

        # Alice guarda 2 charlas ayer -> genera pending_options
        await bridge.record_memory(
            sess_alice_auth,
            "Tema: medicina. Resumen: Tomar vitamina.",
            consent_granted=True,
            metadata={"kind": "conversation", "topic": "medicina", "summary": "Tomar vitamina."},
            created_at=now - timedelta(days=1),
        )
        await bridge.record_memory(
            sess_alice_auth,
            "Tema: compras. Resumen: Comprar pan.",
            consent_granted=True,
            metadata={"kind": "conversation", "topic": "compras", "summary": "Comprar pan."},
            created_at=now - timedelta(days=1, minutes=-5),
        )

        recall = ConversationRecallManager(bridge, now_fn=lambda: now)
        orch = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=_FakeLocalAI(),
            cognitive_bridge=bridge,
            remote_tasks=RemoteTaskManager(_FakeRemoteAI(), bus=bus),
            recall=recall,
        )

        # KNOWN no puede consultar historial privado
        r_known = await orch.handle_user_turn("¿qué hablamos ayer?", sess_alice_known)
        assert "verificar tu identidad" in r_known.immediate_text

        # AUTHENTICATED sí ve sus 2 opciones pendientes
        r_auth = await orch.handle_user_turn("¿qué hablamos ayer?", sess_alice_auth)
        assert "Encontré 2 temas" in r_auth.immediate_text
        assert len(recall.pending_options) == 2

        # Cambia sesión a Bob (o invitado consecutivo): no puede seleccionar las opciones de Alice
        r_bob_sel = await orch.handle_user_turn("la primera", sess_bob_auth)
        assert "Tomar vitamina" not in r_bob_sel.immediate_text
        assert len(recall.pending_options) == 0

        # Respuesta tardía de Odonato dirigida a la sesión de Alice debe descartarse si ya está Bob
        sessions = IdentitySessionManager(cache=cache)
        sessions._current = sess_bob_auth
        voice = AsyncMock()
        coord = AkisInteractiveCoordinator(
            bus=bus,
            orchestrator=orch,
            display=display,
            sessions=sessions,
            cache=cache,
            sync_svc=BiometricSyncService(remote=AsyncMock(), cache=cache, outbox=outbox),
            routines=RoutineManager(),
            reminders=ReminderService(cache=cache),
            voice=voice,
        )
        await coord._on_remote_completed(
            Event(
                topic="REMOTE_QUERY_COMPLETED",
                payload={"task_id": "t1", "person_id": "u-alice", "session_id": sess_alice_auth.session_id, "text": "Secreto de Alice"},
            )
        )
        voice.speak_response.assert_not_called()
    finally:
        await display.stop()
        await bus.stop()
        await cache.close()


@pytest.mark.asyncio
async def test_regression_2_offline_reconnect_idempotency_and_gallery_rebuild_preserves_memories(tmp_path: Path) -> None:
    db_path = tmp_path / "reg2.db"
    # Simular base SQLite previa sin columnas nuevas para verificar migración sin pérdida
    async with aiosqlite.connect(str(db_path)) as raw:
        await raw.executescript(
            """
            CREATE TABLE users (
                id TEXT PRIMARY KEY, display_name TEXT NOT NULL, role TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1, face_embedding TEXT,
                model_id TEXT NOT NULL DEFAULT 'vladmandic-face-api',
                model_version TEXT NOT NULL DEFAULT '1.7.15',
                preprocessing_version TEXT NOT NULL DEFAULT 'rgb-crop-v1',
                updated_at TEXT, synced_at TEXT NOT NULL, expires_at TEXT NOT NULL
            );
            CREATE TABLE user_face_encodings (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, face_encoding TEXT NOT NULL,
                quality_score REAL, source TEXT,
                model_id TEXT NOT NULL DEFAULT 'vladmandic-face-api',
                model_version TEXT NOT NULL DEFAULT '1.7.15',
                preprocessing_version TEXT NOT NULL DEFAULT 'rgb-crop-v1',
                created_at TEXT
            );
            CREATE TABLE user_cognitive_profiles (
                user_id TEXT PRIMARY KEY, bio_summary TEXT NOT NULL DEFAULT '',
                preferred_tone TEXT NOT NULL DEFAULT 'warm', verbosity_level INTEGER NOT NULL DEFAULT 2,
                facts TEXT NOT NULL DEFAULT '[]', negative_guidelines TEXT NOT NULL DEFAULT '[]',
                is_learning_paused INTEGER NOT NULL DEFAULT 0, updated_at TEXT
            );
            CREATE TABLE robot_memories (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, memory_text TEXT NOT NULL,
                embedding_1536 TEXT, metadata TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
            );
            CREATE TABLE local_reminders (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, kind TEXT NOT NULL,
                title TEXT NOT NULL, dosage_note TEXT NOT NULL DEFAULT '',
                scheduled_hhmm TEXT NOT NULL, last_triggered_date TEXT, is_active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE outbox_events (
                event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL, person_id TEXT,
                payload TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
                retry_count INTEGER NOT NULL DEFAULT 0, last_error TEXT,
                created_at TEXT NOT NULL, synced_at TEXT
            );
            INSERT INTO users (id, display_name, role, is_active, synced_at, expires_at)
            VALUES ('u1', 'Iván', 'admin', 1, '2026-12-01T00:00:00+00:00', '2099-01-01T00:00:00+00:00');
            INSERT INTO robot_memories VALUES ('m-legacy', 'u1', 'Recuerdo previo', NULL, '{}', '2026-12-01T00:00:00+00:00');
            """
        )
        await raw.commit()

    cache = AkisCacheDB(db_path=db_path)
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bridge = CognitiveContextBridge(cache=cache, outbox=outbox)

    try:
        await cache.upsert_users([{"id": "u-rev", "display_name": "Revocado", "role": "user", "is_active": True}])
        await cache.upsert_cognitive_profiles([{"user_id": "u1", "auto_memory_consent": True, "is_learning_paused": False}])
        sess = ActiveSession("u1", "Iván", "admin", IdentityState.AUTHENTICATED, datetime.now(timezone.utc) + timedelta(minutes=5))
        sess_rev = ActiveSession("u-rev", "Revocado", "user", IdentityState.AUTHENTICATED, datetime.now(timezone.utc) + timedelta(minutes=5))

        # Escritura atómica con ID estable e idempotencia ante reintento
        mem_id = await bridge.record_memory(sess, "Prefiere té sin azúcar", consent_granted=True, memory_id="mem-stable-1")
        await bridge.record_memory(sess, "Prefiere té sin azúcar", consent_granted=True, memory_id="mem-stable-1")
        await bridge.record_memory(sess_rev, "Dato de usuario revocado", consent_granted=True, memory_id="mem-rev-1")

        mems_u1 = await cache.list_user_memories("u1")
        assert len(mems_u1) == 2  # m-legacy + mem-stable-1 sin duplicados

        # Sincronización con Odonato: biometric_access_logs se confirma, robot_memory queda pending_remote_contract
        await outbox.enqueue(
            "biometric_access_log",
            {"person_id": "u1", "status": "AUTHENTICATED", "score": 0.91, "liveness_verified": True},
            person_id="u1",
        )

        class _FakeRemoteBio:
            async def fetch_biometric_snapshot(self):
                return {
                    "users": [{"id": "u1", "display_name": "Iván", "role": "admin", "is_active": True}],
                    "user_face_encodings": [],
                }

        bio_client = OdonatoBiometricClient(api_url="http://127.0.0.1:9999", db_dsn="")
        fake_conn = AsyncMock()
        fake_acq = MagicMock()
        fake_acq.__aenter__ = AsyncMock(return_value=fake_conn)
        fake_acq.__aexit__ = AsyncMock(return_value=None)
        fake_pool = MagicMock()
        fake_pool.acquire.return_value = fake_acq
        bio_client._pool = fake_pool
        sync_svc = BiometricSyncService(
            remote=type("R", (), {
                "fetch_biometric_snapshot": _FakeRemoteBio().fetch_biometric_snapshot,
                "send_outbox_event": bio_client.send_outbox_event,
            })(),
            cache=cache,
            outbox=outbox,
        )
        res = await sync_svc.sync_once()
        assert res["outbox_flushed"] == 1  # solo biometric_access_logs

        conn = cache._require_conn()
        cur = await conn.execute("SELECT status FROM outbox_events WHERE event_id = 'mem-stable-1'")
        row = await cur.fetchone()
        assert row is not None and row[0] == "pending_remote_contract"

        # Rebuild preserva memorias de u1 y purga las de u-rev
        await cache.rebuild_from_snapshot(
            {
                "users": [{"id": "u1", "display_name": "Iván", "role": "admin", "is_active": True}],
                "user_face_encodings": [],
            }
        )
        assert len(await cache.list_user_memories("u1")) == 2
        assert len(await cache.list_user_memories("u-rev")) == 0
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_regression_3_missing_consent_paused_learning_and_expired_memory(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "reg3.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bridge = CognitiveContextBridge(cache=cache, outbox=outbox)

    try:
        await cache.upsert_users([{"id": "u1", "display_name": "Iván", "role": "admin", "is_active": True}])
        await cache.upsert_cognitive_profiles([{"user_id": "u1", "auto_memory_consent": False, "is_learning_paused": False}])
        sess = ActiveSession("u1", "Iván", "admin", IdentityState.AUTHENTICATED, datetime.now(timezone.utc) + timedelta(minutes=5))

        # Falta auto_memory_consent -> guardado automático omitido
        with pytest.raises(SecurityBoundaryError):
            await bridge.record_memory(sess, "Turno automático", auto_save=True)

        # Orden expresa "recuerda que..." sí funciona si learning no está pausado
        await bridge.record_memory(sess, "Dato explícito", consent_granted=True, auto_save=False, memory_id="mem-exp-1")
        assert len(await cache.list_user_memories("u1")) == 1

        # Pausa de aprendizaje cancela evento pendiente antes de sincronizar
        await cache.upsert_cognitive_profiles([{"user_id": "u1", "auto_memory_consent": False, "is_learning_paused": True}])
        await outbox.cancel_pending_for_person("u1", event_type="robot_memory")
        conn = cache._require_conn()
        cur = await conn.execute("SELECT status FROM outbox_events WHERE event_id = 'mem-exp-1'")
        assert (await cur.fetchone())[0] == "cancelled_consent"

        # Recuerdo caducado se excluye y se purga
        await cache.upsert_cognitive_profiles([{"user_id": "u1", "auto_memory_consent": True, "is_learning_paused": False}])
        past = datetime.now(timezone.utc) - timedelta(days=10)
        await bridge.record_memory(sess, "Recuerdo viejo", consent_granted=True, retention_days=1, created_at=past, memory_id="mem-old")
        assert all(m["id"] != "mem-old" for m in await cache.list_user_memories("u1"))
        purged = await cache.purge_expired_memories()
        assert purged >= 1
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_regression_4_reminder_without_session_and_tts_failure_retry(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "reg4.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=16)
    display = DisplayService()
    await bus.start()
    await display.start()

    try:
        await cache.upsert_users([{"id": "u1", "display_name": "Elena", "role": "user", "is_active": True}])
        reminders = ReminderService(cache=cache, grace_minutes=1440, max_delivery_attempts=3)
        now = datetime.now()
        await reminders.sync_reminders(
            [ReminderItem("rem-1", "u1", "medication", "Losartán 50mg", "Con agua", now.strftime("%H:%M"))]
        )

        voice = AsyncMock()
        voice.speak_response.side_effect = [RuntimeError("tts_down"), None]

        sessions = IdentitySessionManager(cache=cache)  # Sin sesión activa
        coord = AkisInteractiveCoordinator(
            bus=bus,
            orchestrator=ConversationOrchestrator(
                router=QueryRouter(),
                local_ai=_FakeLocalAI(),
                cognitive_bridge=CognitiveContextBridge(cache=cache, outbox=outbox),
                remote_tasks=RemoteTaskManager(_FakeRemoteAI(), bus=bus),
            ),
            display=display,
            sessions=sessions,
            cache=cache,
            sync_svc=BiometricSyncService(remote=AsyncMock(), cache=cache, outbox=outbox),
            routines=RoutineManager(),
            reminders=reminders,
            voice=voice,
        )

        # 1er intento: falla TTS -> no se marca entregado
        assert await coord.process_due_reminders_once() == 0
        assert len(await reminders.list_due_reminders()) == 1

        # 2do intento: sin sesión activa -> aviso genérico sin revelar título privado
        assert await coord.process_due_reminders_once() == 1
        spoken = voice.speak_response.call_args_list[1].args[0]
        assert spoken == "Tienes un recordatorio programado."

        # 3er intento: no duplica aviso ya entregado
        assert await coord.process_due_reminders_once() == 0

        # Con sesión KNOWN: consulta por voz de recordatorios pasados y próximos
        await reminders.sync_reminders(
            [ReminderItem("rem-2", "u1", "appointment", "Control dental", "", "23:59")]
        )
        sessions._current = ActiveSession("u1", "Elena", "user", IdentityState.KNOWN, datetime.now(timezone.utc) + timedelta(minutes=5))
        res_sched = await coord.handle_user_text("Robot, ¿tuve o tengo algún recordatorio?", speak=False)
        assert "Losartán 50mg" in res_sched["reply"]
        assert "Control dental" in res_sched["reply"]
    finally:
        await display.stop()
        await bus.stop()
        await cache.close()


@pytest.mark.asyncio
async def test_regression_5_http_without_identity_cannot_access_private_conversation(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "reg5.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=16)
    display = DisplayService()
    await bus.start()
    await display.start()

    try:
        # Exigir token cuando escucha fuera de loopback
        with pytest.raises(ValueError):
            create_akis_http_app(health_eval_fn=AsyncMock(return_value={"status": "healthy"}), api_token="", require_token=True)

        await cache.upsert_users([{"id": "u-alice", "display_name": "Alice", "role": "user", "is_active": True}])
        await cache.upsert_cognitive_profiles([{"user_id": "u-alice", "auto_memory_consent": True}])
        bridge = CognitiveContextBridge(cache=cache, outbox=outbox)
        now = datetime.now(timezone.utc)
        sess_alice = ActiveSession("u-alice", "Alice", "user", IdentityState.AUTHENTICATED, now + timedelta(minutes=5))
        await bridge.record_memory(
            sess_alice,
            "Tema: secreto bancario. Resumen: Clave privada.",
            consent_granted=True,
            metadata={"kind": "conversation", "topic": "secreto bancario", "summary": "Clave privada."},
            created_at=now - timedelta(days=1),
        )

        sessions = IdentitySessionManager(cache=cache)
        sessions._current = sess_alice  # Cámara tiene a Alice autenticada en vivo
        orch = ConversationOrchestrator(
            router=QueryRouter(),
            local_ai=_FakeLocalAI(),
            cognitive_bridge=bridge,
            remote_tasks=RemoteTaskManager(_FakeRemoteAI(), bus=bus),
            recall=ConversationRecallManager(bridge, now_fn=lambda: now),
        )
        coord = AkisInteractiveCoordinator(
            bus=bus,
            orchestrator=orch,
            display=display,
            sessions=sessions,
            cache=cache,
            sync_svc=BiometricSyncService(remote=AsyncMock(), cache=cache, outbox=outbox),
            routines=RoutineManager(),
            reminders=ReminderService(cache=cache),
        )

        async def _http_chat(text: str, speak: bool):
            http_guest = ActiveSession("http-guest", "Invitado HTTP", "guest", IdentityState.UNKNOWN, now + timedelta(minutes=1))
            return await coord.handle_user_text(text, speak=speak, use_live_camera_session=False, session_override=http_guest)

        app = create_akis_http_app(
            health_eval_fn=AsyncMock(return_value={"status": "healthy", "components": {"camera": {"state": "healthy"}}}),
            chat_handler_fn=_http_chat,
            api_token="tok-123",
            require_token=True,
        )
        client = TestClient(app)

        # /health mínimo
        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json() == {"status": "healthy", "version": "2.0.0", "components": {"camera": "healthy"}}

        # /akis/chat no hereda a Alice y bloquea historial privado
        r_c = client.post("/akis/chat", headers={"x-akis-token": "tok-123"}, json={"text": "¿qué hablamos ayer?", "speak": False})
        assert r_c.status_code == 200
        body = r_c.json()
        assert body["user"] == "Invitado HTTP"
        assert "Clave privada" not in body["reply"]
        assert "verificar tu identidad" in body["reply"]
    finally:
        await display.stop()
        await bus.stop()
        await cache.close()
