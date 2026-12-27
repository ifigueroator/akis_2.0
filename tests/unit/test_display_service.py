from src.core.health import HealthState
from src.display.ili9488 import NullDisplayBackend, rgb888_to_rgb666
from src.display.renderer import AccessibleUIRenderer
from src.display.service import DisplayService
from src.interfaces.display import DisplayMode, DisplayState


def test_rgb888_to_rgb666_masks_lower_two_bits() -> None:
    raw = bytes([255, 131, 3])
    conv = rgb888_to_rgb666(raw)
    assert list(conv) == [252, 128, 0]


async def test_display_service_renders_all_modes_non_blocking() -> None:
    backend = NullDisplayBackend()
    renderer = AccessibleUIRenderer(480, 320)
    svc = DisplayService(backend=backend, renderer=renderer)

    await svc.start()
    assert backend.is_open is True

    await svc.render(
        DisplayState(
            mode=DisplayMode.LISTENING,
            title="AKIS",
            subtitle="Recuerda tu pastilla a las 09:00",
            user_label="Elena",
            odonato_online=True,
        )
    )
    assert svc.frames_rendered == 2
    assert backend.last_rgb666_len == 480 * 320 * 3
    assert svc.health_check().state == HealthState.HEALTHY

    await svc.stop()
    assert backend.is_open is False



import asyncio
from unittest.mock import AsyncMock

from src.biometrics.session import IdentitySessionManager
from src.coordinator import AkisInteractiveCoordinator
from src.core.events import BoundedEventBus, Event
from src.display.touch import NullTouchBackend, TouchPoint, TouchService, map_raw_to_screen
from src.interfaces.display import TOUCH_BUTTONS, hit_test_touch_button
from src.memory import AkisCacheDB
from src.odonato_client import BiometricSyncService
from src.routines import ReminderService, RoutineManager


def test_map_raw_to_screen_clamps_and_inverts() -> None:
    assert map_raw_to_screen(200, 200, invert_x=True) == (479, 0)
    assert map_raw_to_screen(3900, 3900, invert_x=True) == (0, 319)
    assert map_raw_to_screen(0, 4095, swap_xy=True, invert_x=False, invert_y=True) == (479, 319)


def test_hit_test_touch_button_matches_all_buttons() -> None:
    for btn in TOUCH_BUTTONS:
        cx = (btn.x1 + btn.x2) // 2
        cy = (btn.y1 + btn.y2) // 2
        assert hit_test_touch_button(cx, cy) == btn.id
    assert hit_test_touch_button(150, 280) is None
    assert hit_test_touch_button(100, 100) is None


async def test_touch_service_debounces_and_emits_tap() -> None:
    backend = NullTouchBackend()
    taps = []

    async def on_tap(pt: TouchPoint) -> None:
        taps.append(pt)

    svc = TouchService(backend=backend, on_tap=on_tap, poll_interval_s=0.01, debounce_s=0.02)
    await svc.start()
    backend.next_point = TouchPoint(x=60, y=280, raw_x=2000, raw_y=2000, pressure=500)
    await asyncio.sleep(0.05)
    assert len(taps) == 1  # held down -> still 1 tap

    backend.next_point = None
    await asyncio.sleep(0.03)
    backend.next_point = TouchPoint(x=240, y=280, raw_x=1500, raw_y=2000, pressure=500)
    await asyncio.sleep(0.04)
    assert len(taps) == 2
    assert svc.health_check().state == HealthState.HEALTHY
    await svc.stop()


def test_renderer_renders_volume_and_shutdown_confirm() -> None:
    renderer = AccessibleUIRenderer(480, 320)
    raw = renderer.render_rgb888(
        DisplayState(
            mode=DisplayMode.IDLE,
            title="AKIS 2.0",
            subtitle="Listo para conversar",
            volume_percent=60,
            shutdown_confirm=True,
        )
    )
    assert len(raw) == 480 * 320 * 3


async def test_coordinator_touch_volume_and_two_tap_poweroff(tmp_path) -> None:
    bus = BoundedEventBus()
    await bus.start()
    cache = AkisCacheDB(tmp_path / "cache.db")

    class _FakeSync:
        def __init__(self):
            self.is_online = False

    class _FakeOrch:
        def __init__(self):
            self.remote_tasks = type("RT", (), {"pending_records": staticmethod(lambda **kw: [])})()

    display = DisplayService(backend=NullDisplayBackend())
    await display.start()
    coord = AkisInteractiveCoordinator(
        bus=bus,
        orchestrator=_FakeOrch(),  # type: ignore[arg-type]
        display=display,
        sessions=IdentitySessionManager(cache),
        cache=cache,
        sync_svc=_FakeSync(),
        routines=RoutineManager(),
        reminders=ReminderService(cache),
    )
    coord._apply_system_volume = AsyncMock(return_value=True)  # type: ignore[method-assign]
    coord._execute_poweroff = AsyncMock(return_value=None)  # type: ignore[method-assign]
    coord._sync_volume_from_system = AsyncMock(return_value=None)  # type: ignore[method-assign]
    await coord.start()

    await bus.publish(Event(topic="TOUCH_TAP", payload={"x": 240, "y": 280}))  # vol_up
    await asyncio.sleep(0.05)
    assert coord._volume_percent == 35
    coord._apply_system_volume.assert_awaited_with(35)

    await bus.publish(Event(topic="TOUCH_TAP", payload={"x": 60, "y": 280}))  # vol_down
    await asyncio.sleep(0.05)
    assert coord._volume_percent == 25

    await bus.publish(Event(topic="TOUCH_TAP", payload={"x": 380, "y": 280}))  # power 1st tap
    await asyncio.sleep(0.05)
    assert coord._execute_poweroff.await_count == 0
    assert display._last_state.shutdown_confirm is True

    await bus.publish(Event(topic="TOUCH_TAP", payload={"x": 380, "y": 280}))  # power 2nd tap
    await asyncio.sleep(0.05)
    assert coord._execute_poweroff.await_count == 1

    await coord.stop()
    await display.stop()
    await bus.stop()


async def test_rl_feedback_persistence_and_display_source(tmp_path) -> None:
    cache = AkisCacheDB(tmp_path / "rl_cache.db")
    await cache.initialize()
    await cache.save_response_feedback(
        user_id="u1",
        query_text="¿Qué hora es?",
        response_text="Son las 10",
        source="local",
        reward=1,
    )
    await cache.save_response_feedback(
        user_id="u1",
        query_text="Explícame la gravedad",
        response_text="Error",
        source="odonato",
        reward=-1,
    )
    summary = await cache.get_feedback_summary(user_id="u1")
    assert summary["likes"] == 1
    assert summary["dislikes"] == 1
    assert summary["source_scores"]["local"]["net"] == 1
    assert summary["source_scores"]["odonato"]["net"] == -1

    renderer = AccessibleUIRenderer(480, 320)
    raw_radxa = renderer.render_rgb888(DisplayState(mode=DisplayMode.IDLE, response_source="local", feedback_state="up"))
    raw_odo = renderer.render_rgb888(DisplayState(mode=DisplayMode.SPEAKING, response_source="odonato", feedback_state="down"))
    assert len(raw_radxa) == 480 * 320 * 3
    assert len(raw_odo) == 480 * 320 * 3
    assert hit_test_touch_button(40, 140) == "thumb_up"
    assert hit_test_touch_button(430, 140) == "thumb_down"
    await cache.close()


async def test_vision_mode_gallery_render_and_image_feedback(tmp_path) -> None:
    from PIL import Image
    img_file = tmp_path / "sample.jpg"
    Image.new("RGB", (320, 240), color=(40, 120, 200)).save(img_file, format="JPEG")

    renderer = AccessibleUIRenderer(480, 320)
    raw_vis = renderer.render_rgb888(DisplayState(mode=DisplayMode.VISION, subtitle="Analizando imagen..."))
    raw_gal = renderer.render_rgb888(
        DisplayState(
            mode=DisplayMode.GALLERY,
            gallery_image_path=str(img_file),
            gallery_index=0,
            gallery_total=1,
        )
    )
    assert len(raw_vis) == 480 * 320 * 3
    assert len(raw_gal) == 480 * 320 * 3

    assert hit_test_touch_button(50, 64, mode=DisplayMode.IDLE) == "photos"
    assert hit_test_touch_button(60, 280, mode=DisplayMode.GALLERY) == "gallery_prev"
    assert hit_test_touch_button(180, 280, mode=DisplayMode.GALLERY) == "gallery_delete"
    assert hit_test_touch_button(300, 280, mode=DisplayMode.GALLERY) == "gallery_next"
    assert hit_test_touch_button(420, 280, mode=DisplayMode.GALLERY) == "gallery_close"

    cache = AkisCacheDB(tmp_path / "rl_img.db")
    await cache.initialize()
    await cache.save_response_feedback(
        user_id="u1",
        query_text="¿Qué tengo en la mano?",
        response_text="Un teléfono celular",
        source="odonato",
        reward=1,
        image_path=str(img_file),
    )
    summary = await cache.get_feedback_summary(user_id="u1")
    assert summary["recent"][0]["image_path"] == str(img_file)
    await cache.close()
