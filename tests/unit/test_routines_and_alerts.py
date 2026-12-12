import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest

from src.core.errors import SecurityBoundaryError
from src.core.events import BoundedEventBus, Event
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue
from src.routines.activity import RoutineManager
from src.routines.alerts import AlertEscalationService
from src.routines.reminders import ReminderItem, ReminderService


async def test_offline_reminders_and_dosage_protection(tmp_path: Path) -> None:
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    svc = ReminderService(cache=cache, grace_minutes=15)

    try:
        await cache.upsert_users([{"id": "u1", "display_name": "Elena", "role": "user", "is_active": True}])
        await svc.sync_reminders(
            [
                ReminderItem("r1", "u1", "medication", "Losartán", "50 mg (según plan)", "09:00"),
                ReminderItem("r2", "u1", "appointment", "Control médico", "", "15:30"),
            ]
        )

        # Prohibido modificar dosis
        with pytest.raises(SecurityBoundaryError):
            svc.modify_medication_dosage("r1", "100 mg")

        # Disparar offline en ventana 09:05
        due1 = await svc.check_due_reminders("u1", now=datetime(2026, 12, 10, 9, 5))
        assert len(due1) == 1
        assert due1[0].title == "Losartán"

        # No duplicar el mismo día
        due2 = await svc.check_due_reminders("u1", now=datetime(2026, 12, 10, 9, 10))
        assert due2 == []
    finally:
        await cache.close()


async def test_inactivity_false_positives_and_alert_escalation(tmp_path: Path) -> None:
    rm = RoutineManager(inactivity_threshold_minutes=120, active_start_hour=7, active_end_hour=22, min_baseline_observations=3)
    base_dt = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)

    # Sin observaciones suficientes -> no dispara falso positivo
    rm.record_activity("u1", at=base_dt)
    assert rm.check_unusual_inactivity("u1", now=base_dt + timedelta(minutes=180)) is False

    # Con línea base suficiente en horario nocturno (23:30) -> no dispara falso positivo
    rm.record_activity("u1", at=base_dt + timedelta(hours=10))
    rm.record_activity("u1", at=base_dt + timedelta(hours=11))
    assert rm.check_unusual_inactivity("u1", now=datetime(2026, 12, 10, 23, 30, tzinfo=timezone.utc)) is False

    # En horario activo (14:00 tras última actividad 21:00? No, 10+11=21h -> probar día siguiente 14:00)
    assert rm.check_unusual_inactivity("u1", now=datetime(2026, 12, 11, 14, 0, tzinfo=timezone.utc)) is True

    # Protocolo verificación -> escalamiento auditable
    cache = AkisCacheDB(db_path=tmp_path / "akis_cache.db")
    await cache.initialize()
    outbox = LocalOutboxQueue(cache)
    bus = BoundedEventBus(maxsize=16)
    events: list[Event] = []
    bus.subscribe("ALERT_VERIFYING", lambda e: events.append(e))
    bus.subscribe("ALERT_ESCALATED", lambda e: events.append(e))
    await bus.start()

    try:
        alerts = AlertEscalationService(cache=cache, outbox=outbox, bus=bus)
        aid = await alerts.start_verification("u1", "inactivity", "Sin respuesta 3h")
        await alerts.escalate(aid, ["cuidador@ejemplo.com"], "No respondió tras verificación")
        await asyncio.sleep(0.05)

        assert [e.topic for e in events] == ["ALERT_VERIFYING", "ALERT_ESCALATED"]
        assert len(await outbox.list_pending()) == 1
    finally:
        await bus.stop()
        await cache.close()

