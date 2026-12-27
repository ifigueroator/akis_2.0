"""Servicio de recordatorios offline-first de citas, actividades y medicamentos."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

from src.core.errors import SecurityBoundaryError
from src.memory.cache_db import AkisCacheDB, cache_operation


@dataclass(frozen=True)
class ReminderItem:
    reminder_id: str
    user_id: str
    kind: str  # "medication" | "appointment" | "activity"
    title: str
    dosage_note: str
    scheduled_hhmm: str
    is_active: bool = True


class ReminderService:
    """Gestiona recordatorios sincronizados en SQLite (operación offline garantizada).

    AKIS no modifica dosis ni tratamientos médicos; los recordatorios de medicamentos
    son estrictamente informativos según el plan previamente autorizado.
    """

    def __init__(
        self,
        cache: AkisCacheDB,
        grace_minutes: int = 15,
        max_delivery_attempts: int = 3,
    ) -> None:
        self.cache = cache
        self.grace_minutes = grace_minutes
        self.max_delivery_attempts = max(1, int(max_delivery_attempts))

    @cache_operation(write=True)
    async def sync_reminders(self, items: Sequence[ReminderItem], *, replace: bool = False) -> int:
        conn = self.cache._require_conn()
        count = 0
        if replace:
            # Desactiva bajas, incluso cuando Odonato devuelve una lista vacía.
            await conn.execute("UPDATE local_reminders SET is_active = 0")
        for item in items:
            try:
                hh, mm = map(int, item.scheduled_hhmm.split(":"))
                if not 0 <= hh < 24 or not 0 <= mm < 60:
                    continue
            except (TypeError, ValueError, AttributeError):
                continue
            await conn.execute(
                """
                INSERT INTO local_reminders (
                    id, user_id, kind, title, dosage_note, scheduled_hhmm, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    user_id = excluded.user_id,
                    kind = excluded.kind,
                    title = excluded.title,
                    dosage_note = excluded.dosage_note,
                    scheduled_hhmm = excluded.scheduled_hhmm,
                    is_active = excluded.is_active
                """,
                (
                    item.reminder_id,
                    item.user_id,
                    item.kind,
                    item.title,
                    item.dosage_note,
                    item.scheduled_hhmm,
                    1 if item.is_active else 0,
                ),
            )
            count += 1
        return count

    def modify_medication_dosage(self, reminder_id: str, new_dosage: str) -> None:
        raise SecurityBoundaryError(
            "AKIS no puede modificar dosis ni tratamientos médicos; consulte a un profesional o cuidador."
        )

    @cache_operation(write=True)
    async def list_due_reminders(
        self,
        user_id: Optional[str] = None,
        *,
        now: Optional[datetime] = None,
    ) -> List[ReminderItem]:
        """Lista recordatorios vencidos y pendientes de entrega sin marcarlos aún como entregados."""
        conn = self.cache._require_conn()
        ref = now or datetime.now()
        today_str = ref.strftime("%Y-%m-%d")
        now_mins = ref.hour * 60 + ref.minute

        await conn.execute("UPDATE local_reminders SET delivery_attempts=0, last_error=NULL WHERE last_attempt_date IS NOT NULL AND last_attempt_date != ?", (today_str,))
        params: list[object] = [datetime.now(timezone.utc).isoformat()]
        sql = """
            SELECT r.id, r.user_id, r.kind, r.title, r.dosage_note, r.scheduled_hhmm,
                   r.last_triggered_date, COALESCE(r.delivery_attempts, 0) AS delivery_attempts
            FROM local_reminders r
            JOIN users u ON u.id = r.user_id
            WHERE r.is_active = 1 AND u.is_active = 1 AND u.expires_at > ?
        """
        if user_id is not None:
            sql += " AND r.user_id = ?"
            params.append(user_id)

        cur = await conn.execute(sql, tuple(params))
        rows = await cur.fetchall()
        due: List[ReminderItem] = []

        for r in rows:
            if r["last_triggered_date"] == today_str:
                continue
            if int(r["delivery_attempts"] or 0) >= self.max_delivery_attempts:
                continue
            try:
                hh, mm = map(int, str(r["scheduled_hhmm"]).split(":"))
                if not 0 <= hh < 24 or not 0 <= mm < 60:
                    continue
            except ValueError:
                continue
            sched_mins = hh * 60 + mm
            diff = now_mins - sched_mins
            if 0 <= diff <= self.grace_minutes:
                due.append(
                    ReminderItem(
                        reminder_id=r["id"],
                        user_id=r["user_id"],
                        kind=r["kind"],
                        title=r["title"],
                        dosage_note=r["dosage_note"],
                        scheduled_hhmm=r["scheduled_hhmm"],
                    )
                )
        return due

    @cache_operation()
    async def list_user_schedule(
        self,
        user_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> Dict[str, List[ReminderItem]]:
        """Devuelve todos los recordatorios activos del usuario separados en pasados, en curso y próximos."""
        conn = self.cache._require_conn()
        ref = now or datetime.now()
        today_str = ref.strftime("%Y-%m-%d")
        now_mins = ref.hour * 60 + ref.minute

        cur = await conn.execute(
            """
            SELECT r.id, r.user_id, r.kind, r.title, r.dosage_note, r.scheduled_hhmm, r.last_triggered_date
            FROM local_reminders r
            JOIN users u ON u.id = r.user_id
            WHERE r.user_id = ? AND r.is_active = 1 AND u.is_active = 1 AND u.expires_at > ?
            ORDER BY r.scheduled_hhmm ASC
            """,
            (user_id, datetime.now(timezone.utc).isoformat()),
        )
        rows = await cur.fetchall()
        schedule: Dict[str, List[ReminderItem]] = {"past": [], "due": [], "upcoming": []}

        for r in rows:
            item = ReminderItem(
                reminder_id=r["id"],
                user_id=r["user_id"],
                kind=r["kind"],
                title=r["title"],
                dosage_note=r["dosage_note"],
                scheduled_hhmm=r["scheduled_hhmm"],
            )
            try:
                hh, mm = map(int, str(r["scheduled_hhmm"]).split(":"))
                if not 0 <= hh < 24 or not 0 <= mm < 60:
                    continue
            except ValueError:
                continue
            sched_mins = hh * 60 + mm
            diff = now_mins - sched_mins
            if r["last_triggered_date"] == today_str or diff > self.grace_minutes:
                schedule["past"].append(item)
            elif diff < 0:
                schedule["upcoming"].append(item)
            else:
                schedule["due"].append(item)
        return schedule

    @cache_operation(write=True)
    async def mark_delivered(self, reminder_id: str, *, now: Optional[datetime] = None) -> None:
        """Marca el recordatorio como entregado únicamente tras confirmar emisión en voz o pantalla."""
        conn = self.cache._require_conn()
        ref = now or datetime.now()
        today_str = ref.strftime("%Y-%m-%d")
        await conn.execute(
            """
            UPDATE local_reminders
            SET last_triggered_date = ?, delivery_attempts = 0, last_error = NULL
            WHERE id = ?
            """,
            (today_str, reminder_id),
        )

    @cache_operation(write=True)
    async def mark_delivery_failed(self, reminder_id: str, error: str) -> int:
        """Registra un fallo de entrega y devuelve el total acumulado de intentos."""
        conn = self.cache._require_conn()
        await conn.execute(
            """
            UPDATE local_reminders
            SET delivery_attempts = COALESCE(delivery_attempts, 0) + 1,
                last_error = ?, last_attempt_date = ?
            WHERE id = ?
            """,
            (error[:200], datetime.now().strftime("%Y-%m-%d"), reminder_id),
        )
        cur = await conn.execute(
            "SELECT COALESCE(delivery_attempts, 0) FROM local_reminders WHERE id = ?",
            (reminder_id,),
        )
        row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def check_due_reminders(self, user_id: str, *, now: Optional[datetime] = None) -> List[ReminderItem]:
        """Compatibilidad: lista vencidos para user_id y los marca entregados."""
        due = await self.list_due_reminders(user_id=user_id, now=now)
        for item in due:
            await self.mark_delivered(item.reminder_id, now=now)
        return due

