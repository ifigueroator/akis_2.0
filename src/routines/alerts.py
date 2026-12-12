"""Protocolo de verificación previa y escalamiento auditable de alertas."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import List, Optional, Sequence
from uuid import uuid4

from src.core.events import BoundedEventBus, Event, EventPriority
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue


@dataclass
class AlertRecord:
    alert_id: str
    user_id: Optional[str]
    alert_type: str
    status: str  # "verifying" | "cancelled_by_user" | "escalated"
    verification_attempts: int = 0
    notified_contacts: List[str] = None  # type: ignore[assignment]


class AlertEscalationService:
    """Verifica si el usuario responde antes de escalar a contactos autorizados."""

    def __init__(
        self,
        cache: AkisCacheDB,
        outbox: LocalOutboxQueue,
        bus: BoundedEventBus,
    ) -> None:
        self.cache = cache
        self.outbox = outbox
        self.bus = bus

    async def start_verification(
        self,
        user_id: Optional[str],
        alert_type: str,
        detail: str = "",
    ) -> str:
        alert_id = str(uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self.cache._require_conn()
        await conn.execute(
            """
            INSERT INTO alert_audit_log (
                id, user_id, alert_type, status, verification_attempts, notified_contacts, detail, created_at
            ) VALUES (?, ?, ?, 'verifying', 1, '[]', ?, ?)
            """,
            (alert_id, user_id, alert_type, detail, now_iso),
        )
        await conn.commit()

        await self.bus.publish(
            Event(
                topic="ALERT_VERIFYING",
                payload={"alert_id": alert_id, "user_id": user_id, "alert_type": alert_type},
                priority=EventPriority.CRITICAL,
            )
        )
        return alert_id

    async def confirm_user_ok(self, alert_id: str) -> None:
        conn = self.cache._require_conn()
        await conn.execute(
            "UPDATE alert_audit_log SET status = 'cancelled_by_user' WHERE id = ?",
            (alert_id,),
        )
        await conn.commit()

    async def escalate(self, alert_id: str, contacts: Sequence[str], detail: str = "") -> None:
        conn = self.cache._require_conn()
        contacts_list = list(contacts)
        await conn.execute(
            "UPDATE alert_audit_log SET status = 'escalated', notified_contacts = ?, detail = ? WHERE id = ?",
            (json.dumps(contacts_list), detail, alert_id),
        )
        await conn.commit()

        await self.bus.publish(
            Event(
                topic="ALERT_ESCALATED",
                payload={"alert_id": alert_id, "contacts": contacts_list, "detail": detail},
                priority=EventPriority.CRITICAL,
            )
        )
        await self.outbox.enqueue(
            "alert_audit",
            {"alert_id": alert_id, "status": "escalated", "contacts": contacts_list, "detail": detail},
        )

