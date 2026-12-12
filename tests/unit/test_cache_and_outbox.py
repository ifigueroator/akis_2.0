from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue


def _vec128(val: float = 0.1) -> list[float]:
    return [val] * 128


async def test_cache_upsert_expiry_purge_and_rebuild(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db", offline_ttl_s=300)
    await cache.initialize()
    try:
        await cache.upsert_users(
            [
                {"id": "u1", "display_name": "Alice", "role": "admin", "is_active": True, "face_embedding": _vec128(0.2)},
                {"id": "u2", "display_name": "Bob", "role": "user", "is_active": False, "face_embedding": _vec128(0.3)},
            ]
        )
        await cache.upsert_face_encodings(
            [{"id": "e1", "user_id": "u1", "face_encoding": _vec128(0.25), "quality_score": 0.95, "source": "enroll"}]
        )

        gallery = await cache.load_active_gallery()
        assert len(gallery) == 2
        assert all(g.person_id == "u1" for g in gallery)

        # Caducidad offline
        future = datetime.now(timezone.utc) + timedelta(seconds=600)
        assert await cache.load_active_gallery(now=future) == []

        # Purga de revocados
        purged = await cache.purge_revoked_and_missing(["u1"])
        assert purged == 1

        # Reconstrucción total
        await cache.rebuild_from_snapshot(
            {
                "users": [{"id": "u3", "display_name": "Carol", "role": "user", "is_active": True, "face_embedding": _vec128(0.5)}],
                "user_face_encodings": [],
            }
        )
        rebuilt = await cache.load_active_gallery()
        assert len(rebuilt) == 1
        assert rebuilt[0].person_id == "u3"
    finally:
        await cache.close()


async def test_outbox_idempotency_retry_and_flush(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache, max_retries=2)
    try:
        eid1 = await outbox.enqueue("biometric_access_log", {"status": "KNOWN"}, person_id="u1", event_id="ev-1")
        eid2 = await outbox.enqueue("biometric_access_log", {"status": "KNOWN"}, person_id="u1", event_id="ev-1")
        assert eid1 == eid2 == "ev-1"
        assert len(await outbox.list_pending()) == 1

        async def failing_sender(_ev: dict) -> None:
            raise ConnectionError("offline")

        assert await outbox.flush(failing_sender) == 0
        assert len(await outbox.list_pending()) == 1
        # Segundo fallo alcanza max_retries=2 -> status='failed'
        assert await outbox.flush(failing_sender) == 0
        assert len(await outbox.list_pending()) == 0

        await outbox.enqueue("biometric_access_log", {"status": "AUTHENTICATED"}, person_id="u1", event_id="ev-2")

        async def ok_sender(_ev: dict) -> None:
            return None

        assert await outbox.flush(ok_sender) == 1
        assert len(await outbox.list_pending()) == 0
    finally:
        await cache.close()

