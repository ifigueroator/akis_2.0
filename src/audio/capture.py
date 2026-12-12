"""Captura de audio ALSA (arecord) con cola acotada y selección de dispositivo."""

import asyncio
from typing import AsyncIterator, Optional

from src.core.health import ComponentHealth, HealthState
from src.core.logging import get_logger

logger = get_logger("audio.capture")


class AlsaAudioCapture:
    """Captura PCM16 mono desde ALSA vía arecord sin crecimiento ilimitado de buffers."""

    name = "audio_capture"

    def __init__(
        self,
        device: str = "plughw:CARD=C925e,DEV=0",
        fallback_device: Optional[str] = None,
        sample_rate: int = 16000,
        chunk_ms: int = 30,
        queue_maxsize: int = 64,
        arecord_binary: str = "arecord",
    ) -> None:
        self.primary_device = device
        self.fallback_device = fallback_device
        self.device = device
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.chunk_bytes = int(sample_rate * 2 * (chunk_ms / 1000.0))
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_maxsize)
        self._arecord_binary = arecord_binary
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._dropped_chunks = 0
        self._consecutive_failures = 0

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    def health_check(self) -> ComponentHealth:
        if not self._running:
            return ComponentHealth(name=self.name, state=HealthState.UNHEALTHY, detail="stopped")
        if self._proc is None or self._proc.returncode is not None:
            return ComponentHealth(name=self.name, state=HealthState.DEGRADED, detail=f"reconnecting ({self.device})")
        return ComponentHealth(name=self.name, state=HealthState.HEALTHY, detail=f"{self.device}@{self.sample_rate}Hz")

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._reader_task = asyncio.create_task(self._read_loop(), name="akis-alsa-capture")
        logger.info(f"AlsaAudioCapture iniciado en {self.device}@{self.sample_rate}Hz")

    async def stop(self) -> None:
        self._running = False
        await self._terminate_proc()
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None

    async def _spawn_arecord(self) -> asyncio.subprocess.Process:
        return await asyncio.create_subprocess_exec(
            self._arecord_binary,
            "-q",
            "-D",
            self.device,
            "-f",
            "S16_LE",
            "-r",
            str(self.sample_rate),
            "-c",
            "1",
            "-t",
            "raw",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

    async def _read_loop(self) -> None:
        while self._running:
            if self.fallback_device and self._consecutive_failures >= 2 and self.device == self.primary_device:
                logger.warning(f"Cambiando captura ALSA a dispositivo de respaldo: {self.fallback_device}")
                self.device = self.fallback_device
            try:
                self._proc = await self._spawn_arecord()
                if self._proc.stdout is None:
                    raise RuntimeError("arecord sin stdout")
                while self._running:
                    chunk = await asyncio.wait_for(self._proc.stdout.readexactly(self.chunk_bytes), timeout=3.0)
                    self._consecutive_failures = 0
                    if self._queue.full():
                        try:
                            self._queue.get_nowait()
                            self._dropped_chunks += 1
                        except asyncio.QueueEmpty:
                            pass
                    self._queue.put_nowait(chunk)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._consecutive_failures += 1
                logger.warning(f"Error en captura ALSA ({self.device}): {exc}")
                await self._terminate_proc()
                if self._running:
                    await asyncio.sleep(1.0)

    async def stream_chunks(self) -> AsyncIterator[bytes]:
        while self._running:
            chunk = await self._queue.get()
            yield chunk

