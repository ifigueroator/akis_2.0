from datetime import datetime
from unittest.mock import AsyncMock

from src.biometrics.session import IdentitySessionManager
from src.cognitive.proactive import ProactiveCompanion
from src.core.events import BoundedEventBus, Event
from src.coordinator import AkisInteractiveCoordinator
from src.display import AccessibleUIRenderer, DisplayService, NullDisplayBackend
from src.interfaces.display import DisplayMode, DisplayState, hit_test_touch_button
from src.memory import AkisCacheDB
from src.routines import ReminderService, RoutineManager


def test_proactive_companion_courtesy_rules() -> None:
    clock = {"m": 1000.0, "dt": datetime(2026, 12, 23, 14, 0)}
    comp = ProactiveCompanion(
        enabled=False,
        idle_before_initiate_s=180.0,
        cooldown_s=900.0,
        max_daily_initiatives=2,
        now_fn=lambda: clock["dt"],
        mono_fn=lambda: clock["m"],
    )
    assert comp.can_initiate(has_recognized_user=True) is False
    comp.set_enabled(True)
    assert comp.can_initiate(has_recognized_user=True) is False  # idle < 180s

    clock["m"] += 200.0
    assert comp.can_initiate(has_recognized_user=False) is False
    assert comp.can_initiate(has_recognized_user=True, is_busy=True) is False
    assert comp.can_initiate(has_recognized_user=True, is_muted=True) is False
    assert comp.can_initiate(has_recognized_user=True) is True

    opener = comp.next_local_opener("Iván", recent_topics=["té verde"])
    assert "Iván" in opener
    comp.mark_initiated()
    assert comp.awaiting_proactive_reply is True
    assert comp.can_initiate(has_recognized_user=True) is False  # cooldown

    # Explicit daytime restriction blocks nighttime when configured
    comp_day = ProactiveCompanion(enabled=True, idle_before_initiate_s=10.0, active_start_hour=8, active_end_hour=22, now_fn=lambda: datetime(2026, 12, 23, 23, 30), mono_fn=lambda: 2000.0)
    comp_day.last_user_activity_ts = 1000.0
    assert comp_day.can_initiate(has_recognized_user=True) is False


def test_proactive_button_hitbox_and_render() -> None:
    assert hit_test_touch_button(400, 64) == "proactive_toggle"
    r = AccessibleUIRenderer(480, 320)
    raw_on = r.render_rgb888(DisplayState(mode=DisplayMode.IDLE, proactive_enabled=True))
    raw_off = r.render_rgb888(DisplayState(mode=DisplayMode.IDLE, proactive_enabled=False))
    assert len(raw_on) == 480 * 320 * 3
    assert len(raw_off) == 480 * 320 * 3
    assert raw_on != raw_off


async def test_coordinator_proactive_toggle_touch_and_voice(tmp_path) -> None:
    bus = BoundedEventBus()
    await bus.start()
    cache = AkisCacheDB(tmp_path / "proactive_cache.db")
    await cache.initialize()

    class _FakeSync:
        is_online = False

    class _FakeOrch:
        remote_tasks = type("RT", (), {"pending_records": staticmethod(lambda **kw: [])})()
        is_odonato_online_fn = staticmethod(lambda: False)

    display = DisplayService(backend=NullDisplayBackend())
    await display.start()
    coord = AkisInteractiveCoordinator(
        bus=bus,
        orchestrator=_FakeOrch(),  # type: ignore[arg-type]
        display=display,
        sessions=IdentitySessionManager(cache),
        cache=cache,
        sync_svc=_FakeSync(),  # type: ignore[arg-type]
        routines=RoutineManager(),
        reminders=ReminderService(cache),
    )
    coord._sync_volume_from_system = AsyncMock(return_value=None)  # type: ignore[method-assign]
    await coord.start()
    assert coord.proactive.enabled is False

    # Touch toggle ON
    await bus.publish(Event(topic="TOUCH_TAP", payload={"x": 400, "y": 64}))
    import asyncio
    await asyncio.sleep(0.05)
    assert coord.proactive.enabled is True
    assert await cache.get_meta("proactive_enabled") == "1"
    assert display._last_state.proactive_enabled is True

    # Voice toggle OFF
    res = await coord.handle_user_text("Robot, desactiva el modo proactivo", speak=False)
    assert "desactivado" in res["reply"].lower()
    assert coord.proactive.enabled is False
    assert await cache.get_meta("proactive_enabled") == "0"

    await coord.stop()
    await display.stop()
    await cache.close()
    await bus.stop()
