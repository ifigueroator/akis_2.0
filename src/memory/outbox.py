"""Cola Outbox local en SQLite para entrega idempotente hacia Odonato."""

from datetime import datetime, timezone
import json
import asyncio
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import uuid4

from src.core.logging import get_logger

from .cache_db import AkisCacheDB, cache_operation

logger = get_logger("memory.outbox")


class LocalOutboxQueue:
    """Gestiona eventos locales pendientes (ej. biometric_access_log) con reintentos acotados."""

    def __init__(self, cache_db: AkisCacheDB, max_retries: int = 5) -> None:
        self.cache = cache_db
        self.max_retries = max_retries
        self._flush_lock = asyncio.Lock()

    @cache_operation(write=True)
    async def enqueue(
        self,
        event_type: str,
        payload: Dict[str, Any],
        *,
        person_id: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> str:
        conn = self.cache._require_conn()
        eid = event_id or str(uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()
        await conn.execute(
            """
            INSERT OR IGNORE INTO outbox_events (
                event_id, event_type, person_id, payload, status, retry_count, created_at
            ) VALUES (?, ?, ?, ?, 'pending', 0, ?)
            """,
            (eid, event_type, person_id, json.dumps(payload, ensure_ascii=False), now_iso),
        )
        return eid

    @cache_operation()
    async def list_pending(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self.cache._require_conn()
        cur = await conn.execute(
            """
            SELECT event_id, event_type, person_id, payload, retry_count, created_at
            FROM outbox_events
            WHERE status = 'pending' AND retry_count < ?
            ORDER BY created_at ASC
            LIMIT ?
            """,
            (self.max_retries, limit),
        )
        rows = await cur.fetchall()
        return [
            {
                "event_id": r["event_id"],
                "event_type": r["event_type"],
                "person_id": r["person_id"],
                "payload": json.loads(r["payload"]),
                "retry_count": r["retry_count"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    @cache_operation(write=True)
    async def mark_synced(self, event_id: str) -> None:
        conn = self.cache._require_conn()
        await conn.execute(
            "UPDATE outbox_events SET status = 'synced', synced_at = ?, last_error = NULL WHERE event_id = ?",
            (datetime.now(timezone.utc).isoformat(), event_id),
        )

    @cache_operation(write=True)
    async def mark_retry_or_failed(self, event_id: str, error: str) -> None:
        conn = self.cache._require_conn()
        await conn.execute(
            """
            UPDATE outbox_events
            SET retry_count = retry_count + 1,
                last_error = ?,
                status = CASE WHEN retry_count + 1 >= ? THEN 'failed' ELSE 'pending' END
            WHERE event_id = ?
            """,
            (error[:300], self.max_retries, event_id),
        )

    @cache_operation(write=True)
    async def cancel_pending_for_person(self, person_id: str, event_type: str = "robot_memory") -> int:
        conn = self.cache._require_conn()
        cur = await conn.execute(
            """
            UPDATE outbox_events
            SET status = 'cancelled_consent', last_error = 'consent_or_learning_paused'
            WHERE person_id = ? AND event_type = ? AND status IN ('pending', 'pending_remote_contract')
            """,
            (person_id, event_type),
        )
        return cur.rowcount

    @cache_operation(write=True)
    async def mark_pending_remote_contract(self, event_id: str, detail: str = "unsupported_remote_contract") -> None:
        conn = self.cache._require_conn()
        await conn.execute(
            "UPDATE outbox_events SET status = 'pending_remote_contract', last_error = ? WHERE event_id = ?",
            (detail[:300], event_id),
        )

    async def flush(self, sender: Callable[[Dict[str, Any]], Awaitable[Any]], limit: int = 50) -> int:
        """Envía eventos pendientes de forma idempotente; marca synced solo con confirmación."""
        async with self._flush_lock:
            return await self._flush_locked(sender, limit)

    async def _flush_locked(self, sender, limit: int) -> int:
        await self.cache.purge_expired_memories()
        pending = await self.list_pending(limit=limit)
        synced = 0
        for ev in pending:
            try:
                if ev["event_type"] == "robot_memory":
                    uid = ev["person_id"]
                    profile = await self.cache.get_cognitive_profile(uid) if uid else None
                    if not uid or not await self.cache.get_user_role(uid) or (profile and profile.get("is_learning_paused")) or (ev["payload"].get("metadata", {}).get("auto_save") and not (profile and profile.get("auto_memory_consent"))):
                        await self.cancel_pending_for_person(uid)
                        continue
                res = await sender(ev)
                if res is False:
                    await self.mark_pending_remote_contract(ev["event_id"])
                    continue
                await self.mark_synced(ev["event_id"])
                synced += 1
            except Exception as exc:
                logger.warning(f"Error enviando outbox event_id={ev['event_id']}: {exc}")
                await self.mark_retry_or_failed(ev["event_id"], str(exc))
        return synced

