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

