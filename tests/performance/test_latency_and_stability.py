"""Pruebas de rendimiento (p50/p95/p99) y estabilidad de colas/memoria."""

import asyncio
import time
import tracemalloc
import numpy as np

from src.camera.downscaler import downscale_rgb_frame
from src.camera.frame_buffer import LatestFrameBuffer
from src.core.events import BoundedEventBus, Event, EventPriority
from src.display.ili9488 import rgb888_to_rgb666
from src.display.renderer import AccessibleUIRenderer
from src.interfaces.camera import FramePacket
from src.interfaces.display import DisplayMode, DisplayState


def _percentile(values: list[float], p: float) -> float:
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), p)), 3)


async def test_pipeline_latency_percentiles_and_bounded_memory() -> None:
    tracemalloc.start()
    bus = BoundedEventBus(maxsize=64)
    handled = 0

    async def handler(_ev: Event) -> None:
        nonlocal handled
        handled += 1

    bus.subscribe("tick", handler)
    await bus.start()

    cam_buf = LatestFrameBuffer(maxsize=2)
    renderer = AccessibleUIRenderer(480, 320)
    raw_640 = b"\x40" * (640 * 480 * 3)

    downscale_ms: list[float] = []
    render_ms: list[float] = []

    try:
        for i in range(60):
            t0 = time.perf_counter()
            npu_bytes = downscale_rgb_frame(raw_640, 640, 480, 320, 320)
            downscale_ms.append((time.perf_counter() - t0) * 1000.0)

            cam_buf.push(
                FramePacket(
                    frame_id=i,
                    width=640,
                    height=480,
                    pixel_format="RGB",
                    data=raw_640,
                    npu_width=320,
                    npu_height=320,
                    npu_data=npu_bytes,
                )
            )
            await bus.publish(Event(topic="tick", priority=EventPriority.NORMAL))

            if i % 6 == 0:
                t1 = time.perf_counter()
                rgb = renderer.render_rgb888(DisplayState(mode=DisplayMode.IDLE, user_label="Elena", odonato_online=True))
                _ = rgb888_to_rgb666(rgb)
                render_ms.append((time.perf_counter() - t1) * 1000.0)

        await asyncio.sleep(0.05)
        current_kb, peak_kb = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        await bus.stop()

    assert cam_buf.size == 2
    assert bus.qsize == 0
    assert handled == 60
    print(
        f"PERF_PERCENTILES: downscale_ms(p50={_percentile(downscale_ms, 50)}, "
        f"p95={_percentile(downscale_ms, 95)}, p99={_percentile(downscale_ms, 99)}) | "
        f"display_ms(p50={_percentile(render_ms, 50)}, p95={_percentile(render_ms, 95)}) | "
        f"mem_peak_mb={round(peak_kb / (1024 * 1024), 2)}"
    )

