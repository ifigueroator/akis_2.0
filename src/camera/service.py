"""Servicio de captura de cámara con GStreamer, buffers acotados y recuperación."""

import asyncio
from collections import deque
from dataclasses import dataclass
import time
from typing import Deque, Dict, Optional, Tuple

from src.core.health import ComponentHealth, HealthState
from src.core.logging import get_logger
from src.interfaces.camera import FramePacket

from .downscaler import downscale_rgb_frame
from .frame_buffer import LatestFrameBuffer
from .pipeline import CameraSourceConfig, build_gst_command

logger = get_logger("camera.service")


@dataclass
class CameraMetrics:
    active_device: str
    frames_captured: int = 0
    frames_dropped: int = 0
    reconnect_count: int = 0
    avg_read_ms: float = 0.0
    fps_actual: float = 0.0
    connected: bool = False


class GStreamerCameraService:
    """Captura frames vía gst-launch-1.0 con recuperación ante desconexión y doble escala."""

    name = "camera"

    def __init__(
        self,
        primary_device: str = "/dev/video20",
        fallback_device: Optional[str] = "/dev/video11",
        width: int = 640,
        height: int = 480,
        fps: int = 10,
        npu_size: int = 320,
        buffer_maxsize: int = 2,
        reconnect_delay_s: float = 2.0,
        read_timeout_s: float = 5.0,
        gst_binary: str = "gst-launch-1.0",
    ) -> None:
        self._primary_device = primary_device
        self._fallback_device = fallback_device
        self._active_device = primary_device
        self._width = width
        self._height = height
        self._fps = fps
        self._npu_size = npu_size
        self._reconnect_delay_s = reconnect_delay_s
        self._read_timeout_s = read_timeout_s
        self._gst_binary = gst_binary

        self._buffer = LatestFrameBuffer(maxsize=buffer_maxsize)
        self._process: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._connected = False
        self._reconnect_count = 0
        self._consecutive_failures = 0
        self._frame_seq = 0
        self._read_durations_ms: Deque[float] = deque(maxlen=30)
        self._frame_timestamps: Deque[float] = deque(maxlen=30)

    def resolution(self) -> Tuple[int, int]:
        return (self._width, self._height)

    async def get_latest_frame(self) -> Optional[FramePacket]:
        return self._buffer.get_latest()

    async def wait_latest_frame(self, timeout_s: float = 2.0) -> Optional[FramePacket]:
        return await self._buffer.wait_latest(timeout_s=timeout_s)

    def health_check(self) -> ComponentHealth:
        if not self._running:
            return ComponentHealth(name=self.name, state=HealthState.UNHEALTHY, detail="stopped")
        if not self._connected:
            return ComponentHealth(
                name=self.name,
                state=HealthState.DEGRADED,
                detail=f"reconnecting ({self._active_device})",
            )
        return ComponentHealth(
            name=self.name,
            state=HealthState.HEALTHY,
            detail=f"{self._active_device} {self._width}x{self._height}@{self._fps}",
        )

    def metrics(self) -> Dict[str, object]:
        avg_ms = (
            round(sum(self._read_durations_ms) / len(self._read_durations_ms), 2)
            if self._read_durations_ms
            else 0.0
        )
        fps_actual = 0.0
        if len(self._frame_timestamps) >= 2:
            span = self._frame_timestamps[-1] - self._frame_timestamps[0]
            if span > 0:
                fps_actual = round((len(self._frame_timestamps) - 1) / span, 2)

        return {
            "active_device": self._active_device,
            "connected": self._connected,
            "frames_captured": self._buffer.captured_count,
            "frames_dropped": self._buffer.dropped_count,
            "buffer_size": self._buffer.size,
            "reconnect_count": self._reconnect_count,
            "avg_read_ms": avg_ms,
            "fps_actual": fps_actual,
        }

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._reader_task = asyncio.create_task(self._capture_loop(), name="akis-camera-capture")
        logger.info(f"CameraService iniciado (primario={self._primary_device}, respaldo={self._fallback_device})")

    async def stop(self) -> None:
        self._running = False
        await self._terminate_process()
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None
        self._connected = False
        self._buffer.clear()
        logger.info("CameraService detenido")

    async def _spawn_pipeline(self, device: str) -> asyncio.subprocess.Process:
        cfg = CameraSourceConfig(
            device=device,
            width=self._width,
            height=self._height,
            fps=self._fps,
        )
        cmd = build_gst_command(cfg, gst_binary=self._gst_binary)
        return await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def _terminate_process(self) -> None:
        proc = self._process
        self._process = None
        if proc is None:
            return
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

    def _select_next_device(self) -> str:
        if (
            self._fallback_device
            and self._consecutive_failures >= 2
            and self._active_device == self._primary_device
        ):
            logger.warning(f"Cambiando a cámara de respaldo: {self._fallback_device}")
            return self._fallback_device
        return self._primary_device if self._consecutive_failures == 0 else self._active_device

    async def _capture_loop(self) -> None:
        frame_byte_len = self._width * self._height * 3
        while self._running:
            self._active_device = self._select_next_device()
            try:
                self._process = await self._spawn_pipeline(self._active_device)
                if self._process.stdout is None:
                    raise RuntimeError("Subproceso GStreamer sin stdout")
                self._connected = True

                while self._running:
                    t0 = time.perf_counter()
                    raw = await asyncio.wait_for(
                        self._process.stdout.readexactly(frame_byte_len),
                        timeout=self._read_timeout_s,
                    )
                    self._consecutive_failures = 0
                    npu_raw = await asyncio.to_thread(downscale_rgb_frame,
                        raw,
                        self._width,
                        self._height,
                        self._npu_size,
                        self._npu_size,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self._read_durations_ms.append(dt_ms)
                    self._frame_timestamps.append(time.monotonic())
                    self._frame_seq += 1

                    self._buffer.push(
                        FramePacket(
                            frame_id=self._frame_seq,
                            width=self._width,
                            height=self._height,
                            pixel_format="RGB",
                            data=raw,
                            source_device=self._active_device,
                            npu_width=self._npu_size,
                            npu_height=self._npu_size,
                            npu_data=npu_raw,
                        )
                    )
            except asyncio.CancelledError:
                raise
            except (asyncio.IncompleteReadError, asyncio.TimeoutError, OSError, RuntimeError) as exc:
                self._connected = False
                self._buffer.clear()
                self._consecutive_failures += 1
                self._reconnect_count += 1
                logger.warning(f"Fallo de captura en {self._active_device}: {exc}; reintentando en {self._reconnect_delay_s}s")
                await self._terminate_process()
                if self._running:
                    await asyncio.sleep(self._reconnect_delay_s)

