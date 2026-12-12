"""Prueba de captura real en hardware Radxa (GStreamer + Logitech C925e)."""

import asyncio
import os
from pathlib import Path
import shutil
import time

import pytest

from src.camera.service import GStreamerCameraService


@pytest.mark.skipif(
    not Path("/dev/video20").exists() or shutil.which("gst-launch-1.0") is None,
    reason="Requiere Radxa con /dev/video20 y gst-launch-1.0",
)
async def test_live_radxa_camera_capture() -> None:
    device = os.getenv("AKIS_CAMERA_DEVICE", "/dev/video20")
    svc = GStreamerCameraService(
        primary_device=device,
        fallback_device="/dev/video11",
        width=640,
        height=480,
        fps=10,
        npu_size=320,
        buffer_maxsize=2,
    )
    t0 = time.perf_counter()
    await svc.start()
    try:
        frame = await svc.wait_latest_frame(timeout_s=5.0)
        assert frame is not None, "No se recibió frame inicial desde la cámara real"
        await asyncio.sleep(2.5)
        metrics = svc.metrics()
    finally:
        await svc.stop()

    elapsed = time.perf_counter() - t0
    print(f"LIVE_METRICS ({elapsed:.2f}s): {metrics}")
    assert metrics["frames_captured"] >= 10
    assert metrics["buffer_size"] <= 2

