"""Constructor de pipelines GStreamer para cámara USB (C925e) y respaldo MIPI-CSI."""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class CameraSourceConfig:
    device: str = "/dev/video20"
    width: int = 640
    height: int = 480
    fps: int = 10
    pixel_format: str = "RGB"
    io_mode: str = "mmap"


def build_gst_command(config: CameraSourceConfig, gst_binary: str = "gst-launch-1.0") -> List[str]:
    """Construye argumentos para gst-launch-1.0 emitiendo frames RGB crudos por stdout (fdsink)."""
    if config.width < 160 or config.height < 120:
        raise ValueError("Resolución mínima inválida para captura")
    if config.fps < 1 or config.fps > 30:
        raise ValueError("FPS fuera de rango permitido (1..30)")
    if not config.device.startswith("/dev/video"):
        raise ValueError(f"Dispositivo de cámara inválido: {config.device}")

    return [
        gst_binary,
        "-q",
        "v4l2src",
        f"device={config.device}",
        f"io-mode={config.io_mode}",
        "!",
        "videorate",
        "drop-only=true",
        "!",
        "videoconvert",
        "!",
        "videoscale",
        "!",
        f"video/x-raw,format={config.pixel_format},width={config.width},height={config.height},framerate={config.fps}/1",
        "!",
        "fdsink",
        "fd=1",
        "sync=false",
    ]

