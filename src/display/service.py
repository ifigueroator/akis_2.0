"""Servicio de pantalla TFT no bloqueante (coalesce de estados + render en hilo)."""

import asyncio
import time
from typing import Optional

from src.core.health import ComponentHealth, HealthState
from src.core.logging import get_logger
from src.interfaces.display import DisplayMode, DisplayState

from .ili9488 import DisplayBackend, NullDisplayBackend
from .renderer import AccessibleUIRenderer

logger = get_logger("display.service")


class DisplayService:
    """Gestiona actualizaciones de pantalla sin bloquear audio, cámara ni IA."""

    name = "display"

    def __init__(
        self,
        backend: Optional[DisplayBackend] = None,
        renderer: Optional[AccessibleUIRenderer] = None,
    ) -> None:
        self.backend: DisplayBackend = backend or NullDisplayBackend()
        self.renderer = renderer or AccessibleUIRenderer()
        self._lock = asyncio.Lock()
        self._running = False
        self._last_state = DisplayState(mode=DisplayMode.IDLE)
        self._frames_rendered = 0
        self._last_render_ms = 0.0

    @property
    def frames_rendered(self) -> int:
        return self._frames_rendered

    @property
    def last_render_ms(self) -> float:
        return self._last_render_ms

    def health_check(self) -> ComponentHealth:
        if not self._running:
            return ComponentHealth(name=self.name, state=HealthState.UNHEALTHY, detail="stopped")
        return ComponentHealth(
            name=self.name,
            state=HealthState.HEALTHY,
            detail=f"mode={self._last_state.mode.value}, frames={self._frames_rendered}",
        )

    async def start(self) -> None:
        if self._running:
            return
        await asyncio.to_thread(self.backend.open)
        self._running = True
        await self.render(self._last_state)
        logger.info("DisplayService iniciado")

    async def stop(self) -> None:
        self._running = False
        await asyncio.to_thread(self.backend.close)
        logger.info("DisplayService detenido")

    async def render(self, state: DisplayState) -> None:
        """Renderiza en segundo hilo (to_thread) para nunca bloquear el event loop."""
        self._last_state = state
        async with self._lock:
            t0 = time.perf_counter()
            rgb = await asyncio.to_thread(self.renderer.render_rgb888, state)
            await asyncio.to_thread(self.backend.write_frame, rgb, self.renderer.width, self.renderer.height)
            self._last_render_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._frames_rendered += 1

