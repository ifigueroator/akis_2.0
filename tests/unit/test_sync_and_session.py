from pathlib import Path
import pytest

from src.biometrics.session import IdentitySessionManager
from src.core.errors import SecurityBoundaryError
from src.interfaces.biometrics import BiometricDecision, IdentityState
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue
from src.odonato_client.sync import BiometricSyncService


class _FakeRemote:
    def __init__(self) -> None:
        self.online = True
        self.users = [
            {"id": "u1", "display_name": "Alice", "role": "admin", "is_active": True, "face_embedding": [0.1] * 128},
            {"id": "u2", "display_name": "Bob", "role": "user", "is_active": True, "face_embedding": [0.2] * 128},
        ]
        self.sent_events: list[dict] = []

    async def fetch_biometric_snapshot(self) -> dict:
        if not self.online:
            raise ConnectionError("odonato unreachable")
        return {"users": list(self.users), "user_face_encodings": []}

    async def send_outbox_event(self, event: dict) -> None:
        if not self.online:
            raise ConnectionError("odonato unreachable")
        self.sent_events.append(event)


async def test_sync_revocation_offline_recovery_and_permissions(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    remote = _FakeRemote()
    sync = BiometricSyncService(remote=remote, cache=cache, outbox=outbox)
    sessions = IdentitySessionManager(cache=cache, session_ttl_s=120)

    try:
        # 1. Sync inicial online
        res = await sync.sync_once()
        assert res["users_upserted"] == 2
        assert sync.is_online is True

        # 2. Sesión KNOWN no autoriza acciones sensibles
        await sessions.apply_decision(
            BiometricDecision(state=IdentityState.KNOWN, person_id="u1", display_name="Alice", liveness_verified=True)
        )
        with pytest.raises(SecurityBoundaryError):
            await sessions.require_permission(require_authenticated=True)

        # 3. Sesión AUTHENTICATED con rol admin sí autoriza
        await sessions.apply_decision(
            BiometricDecision(state=IdentityState.AUTHENTICATED, person_id="u1", display_name="Alice", liveness_verified=True)
        )
        sess = await sessions.require_permission(require_authenticated=True, allowed_roles=("admin",))
        assert sess.person_id == "u1"

        # 4. Odonato cae -> operación offline + evento outbox encolado
        remote.online = False
        await outbox.enqueue("biometric_access_log", {"person_id": "u1", "status": "AUTHENTICATED", "score": 0.95})
        with pytest.raises(ConnectionError):
            await sync.sync_once()
        assert sync.is_online is False

        # 5. Reconexión + revocación de u1 (is_active=False)
        remote.online = True
        remote.users[0]["is_active"] = False
        res2 = await sync.sync_once()
        assert res2["revoked_purged"] == 1
        assert res2["outbox_flushed"] == 1
        assert len(remote.sent_events) == 1

        # Sesión de u1 queda bloqueada tras revocación
        with pytest.raises(SecurityBoundaryError):
            await sessions.require_permission(require_authenticated=True)
    finally:
        await cache.close()

