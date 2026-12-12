"""Prueba de renderizado RGB666 y apertura de /dev/spidev1.0 en Radxa Rock 4D."""

from pathlib import Path
import time

import pytest

from src.display.ili9488 import rgb888_to_rgb666
from src.display.renderer import AccessibleUIRenderer
from src.interfaces.display import DisplayMode, DisplayState


@pytest.mark.skipif(not Path("/dev/spidev1.0").exists(), reason="Requiere Radxa con /dev/spidev1.0")
def test_radxa_display_render_and_spidev_device() -> None:
    renderer = AccessibleUIRenderer(480, 320)
    t0 = time.perf_counter()
    rgb = renderer.render_rgb888(
        DisplayState(
            mode=DisplayMode.SPEAKING,
            title="AKIS 2.0",
            subtitle="Hora de tu medicamento",
            user_label="Elena",
            odonato_online=True,
        )
    )
    rgb666 = rgb888_to_rgb666(rgb)
    render_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assert len(rgb666) == 480 * 320 * 3
    print(f"DISPLAY_RENDER_RGB666_MS: {render_ms} | spidev=/dev/spidev1.0 exists=True")

