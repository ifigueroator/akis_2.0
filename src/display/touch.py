"""Driver SPI XPT2046 y servicio táctil no bloqueante para pantalla TFT 480x320."""

import asyncio
import statistics
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional, Protocol

from src.core.health import ComponentHealth, HealthState
from src.core.logging import get_logger

logger = get_logger("display.touch")


@dataclass(frozen=True)
class TouchPoint:
    x: int
    y: int
    raw_x: int
    raw_y: int
    pressure: int


class TouchBackend(Protocol):
    def open(self) -> bool: ...
    def read_touch(self) -> Optional[TouchPoint]: ...
    def close(self) -> None: ...


class NullTouchBackend:
    """Backend táctil simulado para pruebas y desarrollo sin hardware."""

    def __init__(self) -> None:
        self.is_open = False
        self.next_point: Optional[TouchPoint] = None

    def open(self) -> bool:
        self.is_open = True
        return True

    def read_touch(self) -> Optional[TouchPoint]:
        return self.next_point

    def close(self) -> None:
        self.is_open = False


def map_raw_to_screen(
    raw_x: int,
    raw_y: int,
    *,
    width: int = 480,
    height: int = 320,
    swap_xy: bool = False,
    invert_x: bool = False,
    invert_y: bool = False,
    raw_x_min: int = 200,
    raw_x_max: int = 3900,
    raw_y_min: int = 200,
    raw_y_max: int = 3900,
) -> tuple[int, int]:
    """Convierte coordenadas crudas 12-bit del XPT2046 a píxeles de pantalla."""
    rx = max(raw_x_min, min(raw_x_max, raw_x))
    ry = max(raw_y_min, min(raw_y_max, raw_y))
    nx = (rx - raw_x_min) / max(1, raw_x_max - raw_x_min)
    ny = (ry - raw_y_min) / max(1, raw_y_max - raw_y_min)
    if swap_xy:
        nx, ny = ny, nx
    if invert_x:
        nx = 1.0 - nx
    if invert_y:
        ny = 1.0 - ny
    px = max(0, min(width - 1, int(round(nx * (width - 1)))))
    py = max(0, min(height - 1, int(round(ny * (height - 1)))))
    return px, py


class XPT2046SpiBackend:
    """Backend SPI + GPIO IRQ real para controlador resistivo XPT2046."""

    _CMD_Z1 = 0xB0
    _CMD_Z2 = 0xC0
    _CMD_X = 0xD0
    _CMD_Y = 0x90

    def __init__(
        self,
        spi_bus: int = 1,
        spi_device: int = 1,
        spi_speed_hz: int = 500000,
        gpio_chip: str = "/dev/gpiochip2",
        irq_pin: int = 14,
        width: int = 480,
        height: int = 320,
        swap_xy: bool = False,
        invert_x: bool = True,
        invert_y: bool = False,
        z_threshold: int = 15,
    ) -> None:
        self.spi_bus = spi_bus
        self.spi_device = spi_device
        self.spi_speed_hz = spi_speed_hz
        self.gpio_chip = gpio_chip
        self.irq_pin = irq_pin
        self.width = width
        self.height = height
        self.swap_xy = swap_xy
        self.invert_x = invert_x
        self.invert_y = invert_y
        self.z_threshold = z_threshold

        self._spi = None
        self._irq_request = None

    def open(self) -> bool:
        try:
            import spidev  # type: ignore

            spi = spidev.SpiDev()
            spi.open(self.spi_bus, self.spi_device)
            spi.max_speed_hz = self.spi_speed_hz
            spi.mode = 0
            self._spi = spi
        except Exception as exc:
            logger.warning(f"No se pudo abrir SPI táctil ({self.spi_bus}.{self.spi_device}): {exc}")
            return False

        if self.irq_pin >= 0:
            try:
                import gpiod  # type: ignore

                self._irq_request = gpiod.request_lines(
                    self.gpio_chip,
                    consumer="akis-touch",
                    config={self.irq_pin: gpiod.LineSettings(direction=gpiod.line.Direction.INPUT)},
                )
            except Exception as exc:
                logger.warning(f"IRQ táctil GPIO no disponible, usando sondeo SPI: {exc}")
                self._irq_request = None

        logger.info(f"XPT2046SpiBackend listo en spidev{self.spi_bus}.{self.spi_device}")
        return True

    def _is_irq_active(self) -> bool:
        if self._irq_request is None:
            return True
        try:
            import gpiod  # type: ignore

            val = self._irq_request.get_value(self.irq_pin)
            return val == gpiod.line.Value.INACTIVE
        except Exception:
            return True

    def _read_12bit(self, cmd: int) -> int:
        if self._spi is None:
            return 0
        resp = self._spi.xfer2([cmd, 0x00, 0x00])
        return ((resp[1] << 8) | resp[2]) >> 3

    def read_touch(self) -> Optional[TouchPoint]:
        if self._spi is None or not self._is_irq_active():
            return None

        z1 = self._read_12bit(self._CMD_Z1)
        if z1 < self.z_threshold:
            return None

        xs = []
        ys = []
        for _ in range(3):
            xs.append(self._read_12bit(self._CMD_X))
            ys.append(self._read_12bit(self._CMD_Y))

        z1_after = max(z1, self._read_12bit(self._CMD_Z1))

        raw_x = int(statistics.median(xs))
        raw_y = int(statistics.median(ys))
        if raw_x <= 0 or raw_x >= 4095 or raw_y <= 0 or raw_y >= 4095:
            return None
        px, py = map_raw_to_screen(
            raw_x,
            raw_y,
            width=self.width,
            height=self.height,
            swap_xy=self.swap_xy,
            invert_x=self.invert_x,
            invert_y=self.invert_y,
        )
        return TouchPoint(x=px, y=py, raw_x=raw_x, raw_y=raw_y, pressure=z1_after)

    def close(self) -> None:
        if self._irq_request is not None:
            try:
                self._irq_request.release()
            except Exception:
                pass
            self._irq_request = None
        if self._spi is not None:
            try:
                self._spi.close()
            except Exception:
                pass
            self._spi = None


class TouchService:
    """Servicio de sondeo táctil asíncrono con antirrebote."""

    name = "touch"

    def __init__(
        self,
        backend: Optional[TouchBackend] = None,
        on_tap: Optional[Callable[[TouchPoint], Awaitable[None]]] = None,
        poll_interval_s: float = 0.02,
        debounce_s: float = 0.18,
    ) -> None:
        self.backend: TouchBackend = backend or NullTouchBackend()
        self.on_tap = on_tap
        self.poll_interval_s = poll_interval_s
        self.debounce_s = debounce_s
        self._running = False
        self._available = False
        self._task: Optional[asyncio.Task[None]] = None
        self._was_pressed = False
        self._last_tap_at = 0.0
        self._taps_count = 0

    def health_check(self) -> ComponentHealth:
        if not self._running:
            return ComponentHealth(name=self.name, state=HealthState.UNHEALTHY, detail="stopped")
        state = HealthState.HEALTHY if self._available else HealthState.DEGRADED
        return ComponentHealth(
            name=self.name,
            state=state,
            detail=f"available={self._available}, taps={self._taps_count}",
        )

    async def start(self) -> None:
        if self._running:
            return
        self._available = await asyncio.to_thread(self.backend.open)
        self._running = True
        if self._available:
            self._task = asyncio.create_task(self._poll_loop(), name="touch-poll")
        logger.info(f"TouchService iniciado (available={self._available})")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await asyncio.to_thread(self.backend.close)
        logger.info("TouchService detenido")

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                point = await asyncio.to_thread(self.backend.read_touch)
                now = time.monotonic()
                if point is not None:
                    if not self._was_pressed and (now - self._last_tap_at) >= self.debounce_s:
                        self._was_pressed = True
                        self._last_tap_at = now
                        self._taps_count += 1
                        logger.info(
                            f"Touch tap x={point.x} y={point.y} (raw={point.raw_x},{point.raw_y} z1={point.pressure})"
                        )
                        if self.on_tap is not None:
                            await self.on_tap(point)
                else:
                    self._was_pressed = False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Error leyendo touch: {exc}")
            await asyncio.sleep(self.poll_interval_s)
