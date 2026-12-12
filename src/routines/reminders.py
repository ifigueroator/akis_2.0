"""Servicio de recordatorios offline-first de citas, actividades y medicamentos."""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence

from src.core.errors import SecurityBoundaryError
from src.memory.cache_db import AkisCacheDB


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

    def __init__(self, cache: AkisCacheDB, grace_minutes: int = 15) -> None:
        self.cache = cache
        self.grace_minutes = grace_minutes

    async def sync_reminders(self, items: Sequence[ReminderItem]) -> int:
        conn = self.cache._require_conn()
        count = 0
        for item in items:
            await conn.execute(
                """
                INSERT INTO local_reminders (
                    id, user_id, kind, title, dosage_note, scheduled_hhmm, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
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
        await conn.commit()
        return count

    def modify_medication_dosage(self, reminder_id: str, new_dosage: str) -> None:
        raise SecurityBoundaryError(
            "AKIS no puede modificar dosis ni tratamientos médicos; consulte a un profesional o cuidador."
        )

    async def check_due_reminders(self, user_id: str, *, now: Optional[datetime] = None) -> List[ReminderItem]:
        conn = self.cache._require_conn()
        ref = now or datetime.now()
        today_str = ref.strftime("%Y-%m-%d")
        now_mins = ref.hour * 60 + ref.minute

        cur = await conn.execute(
            """
            SELECT id, user_id, kind, title, dosage_note, scheduled_hhmm, last_triggered_date
            FROM local_reminders
            WHERE user_id = ? AND is_active = 1
            """,
            (user_id,),
        )
        rows = await cur.fetchall()
        due: List[ReminderItem] = []

        for r in rows:
            if r["last_triggered_date"] == today_str:
                continue
            hh, mm = map(int, str(r["scheduled_hhmm"]).split(":"))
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
                await conn.execute(
                    "UPDATE local_reminders SET last_triggered_date = ? WHERE id = ?",
                    (today_str, r["id"]),
                )

        if due:
            await conn.commit()
        return due

