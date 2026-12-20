"""Servicio de sincronización biométrica Odonato <-> akis_cache.db."""

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Protocol

from src.core.health import ComponentHealth, HealthState
from src.core.logging import get_logger
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue
from src.routines.reminders import ReminderItem, ReminderService

logger = get_logger("odonato_client.sync")


class BiometricRemoteSource(Protocol):
    async def fetch_biometric_snapshot(self) -> Dict[str, Any]: ...
    async def send_outbox_event(self, event: Dict[str, Any]) -> bool | None: ...


class BiometricSyncService:
    """Sincroniza identidades, purga revocados y drena el Outbox de forma segura."""

    name = "biometric_sync"

    def __init__(
        self,
        remote: BiometricRemoteSource,
        cache: AkisCacheDB,
        outbox: LocalOutboxQueue,
        reminders: Optional[ReminderService] = None,
    ) -> None:
        self.remote = remote
        self.cache = cache
        self.outbox = outbox
        self.reminders = reminders
        self._lock = asyncio.Lock()
        self._online = False
        self._last_error: str = ""

    async def _sync_snapshot_reminders(self, snapshot: Dict[str, Any]) -> int:
        raw_rems = snapshot.get("reminders")
        if self.reminders is None or not raw_rems:
            return 0
        items = [
            ReminderItem(
                reminder_id=str(r["reminder_id"]),
                user_id=str(r["user_id"]),
                kind=str(r.get("kind") or "activity"),
                title=str(r["title"]),
                dosage_note=str(r.get("dosage_note") or ""),
                scheduled_hhmm=str(r["scheduled_hhmm"]),
                is_active=bool(r.get("is_active", True)),
            )
            for r in raw_rems
        ]
        return await self.reminders.sync_reminders(items)

    @property
    def is_online(self) -> bool:
        return self._online

    def health_check(self) -> ComponentHealth:
        if not self._online:
            return ComponentHealth(
                name=self.name,
                state=HealthState.DEGRADED,
                detail=f"offline_mode ({self._last_error or 'pending'})",
            )
        return ComponentHealth(name=self.name, state=HealthState.HEALTHY, detail="synced")

    async def sync_once(self) -> Dict[str, int]:
        """Sincroniza usuarios activos, purga revocados y envía outbox pendiente."""
        async with self._lock:
            try:
                snapshot = await self.remote.fetch_biometric_snapshot()
                users = snapshot.get("users", [])
                encodings = snapshot.get("user_face_encodings", [])

                active_ids = [str(u["id"]) for u in users if u.get("is_active", True)]
                upserted_u = await self.cache.upsert_users(users)
                upserted_e = await self.cache.upsert_face_encodings(encodings)
                purged = await self.cache.purge_revoked_and_missing(active_ids)
                await self._sync_snapshot_reminders(snapshot)

                # Purga de recuerdos caducados y cancelación de eventos si el usuario pausó aprendizaje o retiró consentimiento
                await self.cache.purge_expired_memories()
                for uid in active_ids:
                    prof = await self.cache.get_cognitive_profile(uid)
                    if prof and prof.get("is_learning_paused"):
                        await self.outbox.cancel_pending_for_person(uid, event_type="robot_memory")

                flushed = await self.outbox.flush(self.remote.send_outbox_event)

                await self.cache.set_meta("last_sync_at", datetime.now(timezone.utc).isoformat())
                self._online = True
                self._last_error = ""
                return {
                    "users_upserted": upserted_u,
                    "encodings_upserted": upserted_e,
                    "revoked_purged": purged,
                    "outbox_flushed": flushed,
                }
            except Exception as exc:
                self._online = False
                self._last_error = str(exc)
                logger.warning(f"Sincronización con Odonato fallida (modo offline activo): {exc}")
                raise

    async def rebuild_cache(self) -> Dict[str, int]:
        """Reconstruye íntegramente akis_cache.db desde Odonato y vacía outbox pendiente."""
        async with self._lock:
            snapshot = await self.remote.fetch_biometric_snapshot()
            await self.cache.rebuild_from_snapshot(snapshot)
            await self._sync_snapshot_reminders(snapshot)
            flushed = await self.outbox.flush(self.remote.send_outbox_event)
            self._online = True
            self._last_error = ""
            return {
                "users": len(snapshot.get("users", [])),
                "encodings": len(snapshot.get("user_face_encodings", [])),
                "outbox_flushed": flushed,
            }

