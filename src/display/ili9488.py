"""Driver SPI + GPIO para pantalla TFT ILI9488 (480x320, formato RGB666)."""

import time
from typing import Any, List, Optional, Protocol
import numpy as np

from src.core.logging import get_logger

logger = get_logger("display.ili9488")


def rgb888_to_rgb666(rgb888_bytes: bytes) -> bytes:
    """Convierte buffer RGB888 (3 bytes/px) a RGB666 (6 bits por canal alineados MSB) para ILI9488 SPI."""
    arr = np.frombuffer(rgb888_bytes, dtype=np.uint8)
    return (arr & 0xFC).tobytes()


class DisplayBackend(Protocol):
    def open(self) -> bool: ...
    def write_frame(self, rgb888_bytes: bytes, width: int, height: int) -> None: ...
    def close(self) -> None: ...


class NullDisplayBackend:
    """Backend simulado cuando no hay hardware SPI físico (PC de desarrollo / pruebas)."""

    def __init__(self) -> None:
        self.is_open = False
        self.frames_written = 0
        self.last_rgb666_len = 0

    def open(self) -> bool:
        self.is_open = True
        return True

    def write_frame(self, rgb888_bytes: bytes, width: int, height: int) -> None:
        rgb666 = rgb888_to_rgb666(rgb888_bytes)
        self.last_rgb666_len = len(rgb666)
        self.frames_written += 1

    def close(self) -> None:
        self.is_open = False


class ILI9488SpiBackend:
    """Backend SPI + gpiod real para ILI9488 480x320 RGB666 en Radxa Rock 4D."""

    def __init__(
        self,
        spi_bus: int = 1,
        spi_device: int = 0,
        spi_speed_hz: int = 32_000_000,
        gpio_chip: str = "/dev/gpiochip2",
        rst_line: int = 15,
        dc_line: int = 31,
    ) -> None:
        self.spi_bus = spi_bus
        self.spi_device = spi_device
        self.spi_speed_hz = spi_speed_hz
        self.gpio_chip = gpio_chip
        self.rst_line = rst_line
        self.dc_line = dc_line
        self._spi: Any = None
        self._gpio_req: Any = None
        self._gpiod_value: Any = None

    def _set_dc(self, high: bool) -> None:
        if self._gpio_req is not None and self._gpiod_value is not None:
            self._gpio_req.set_value(self.dc_line, self._gpiod_value.ACTIVE if high else self._gpiod_value.INACTIVE)

    def _set_rst(self, high: bool) -> None:
        if self._gpio_req is not None and self._gpiod_value is not None:
            self._gpio_req.set_value(self.rst_line, self._gpiod_value.ACTIVE if high else self._gpiod_value.INACTIVE)

    def _write_cmd(self, cmd: int, data: Optional[List[int]] = None) -> None:
        self._set_dc(False)
        self._spi.writebytes([cmd])
        if data:
            self._set_dc(True)
            self._spi.writebytes(data)

    def _init_ili9488(self) -> None:
        self._set_rst(True)
        time.sleep(0.02)
        self._set_rst(False)
        time.sleep(0.05)
        self._set_rst(True)
        time.sleep(0.12)

        self._write_cmd(0x01)  # Software Reset
        time.sleep(0.12)
        self._write_cmd(0x11)  # Sleep Out
        time.sleep(0.12)
        self._write_cmd(0x3A, [0x66])  # 18-bit/pixel (RGB666)
        self._write_cmd(0x36, [0x20])  # Landscape 480x320 RGB
        self._write_cmd(0xB1, [0xA0])  # Frame Rate Control
        self._write_cmd(0xB4, [0x02])  # Display Inversion Control
        self._write_cmd(0x20)          # Display Inversion OFF
        self._write_cmd(0x29)          # Display ON
        time.sleep(0.05)

    def open(self) -> bool:
        try:
            import gpiod  # type: ignore
            from gpiod.line import Direction, Value  # type: ignore
            import spidev  # type: ignore

            spi = spidev.SpiDev()
            spi.open(self.spi_bus, self.spi_device)
            spi.max_speed_hz = self.spi_speed_hz
            spi.mode = 0

            gpio_req = gpiod.request_lines(
                self.gpio_chip,
                consumer="akis2-ili9488",
                config={
                    self.rst_line: gpiod.LineSettings(direction=Direction.OUTPUT, output_value=Value.ACTIVE),
                    self.dc_line: gpiod.LineSettings(direction=Direction.OUTPUT, output_value=Value.INACTIVE),
                },
            )
            self._spi = spi
            self._gpio_req = gpio_req
            self._gpiod_value = Value
            self._init_ili9488()
            logger.info(f"ILI9488 SPI + GPIO inicializado (/dev/spidev{self.spi_bus}.{self.spi_device}, {self.gpio_chip})")
            return True
        except Exception as exc:
            logger.warning(f"No se pudo abrir SPI/GPIO ILI9488 ({exc})")
            return False

    def write_frame(self, rgb888_bytes: bytes, width: int, height: int) -> None:
        if self._spi is None:
            return
        self._write_cmd(0x2A, [0, 0, (width - 1) >> 8, (width - 1) & 0xFF])
        self._write_cmd(0x2B, [0, 0, (height - 1) >> 8, (height - 1) & 0xFF])
        self._write_cmd(0x2C)
        self._set_dc(True)

        rgb666 = rgb888_to_rgb666(rgb888_bytes)
        chunk_size = 4096
        for idx in range(0, len(rgb666), chunk_size):
            self._spi.writebytes2(rgb666[idx : idx + chunk_size])

    def close(self) -> None:
        if self._spi is not None:
            self._spi.close()
            self._spi = None
        if self._gpio_req is not None:
            self._gpio_req.release()
            self._gpio_req = None
