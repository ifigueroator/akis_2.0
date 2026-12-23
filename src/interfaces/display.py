"""Contratos de pantalla TFT ILI9488 no bloqueante (Fase 10)."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol, Tuple


class DisplayMode(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ALERT = "alert"
    OFFLINE = "offline"


@dataclass(frozen=True)
class TouchButton:
    id: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


TOUCH_BUTTONS: Tuple[TouchButton, ...] = (
    TouchButton(id="vol_down", label="- VOL", x1=14, y1=254, x2=108, y2=310),
    TouchButton(id="vol_up", label="+ VOL", x1=196, y1=254, x2=290, y2=310),
    TouchButton(id="power", label="APAGAR", x1=306, y1=254, x2=466, y2=310),
)


_FINGER_HITBOXES: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("vol_down", 0, 240, 122, 319),
    ("vol_up", 182, 240, 298, 319),
    ("power", 302, 240, 479, 319),
)


def hit_test_touch_button(x: int, y: int) -> Optional[str]:
    """Devuelve el id del botón táctil en (x, y) con margen cómodo para dedo, o None."""
    for btn_id, x1, y1, x2, y2 in _FINGER_HITBOXES:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return btn_id
    return None


@dataclass(frozen=True)
class DisplayState:
    mode: DisplayMode
    title: str = "AKIS"
    subtitle: str = ""
    user_label: Optional[str] = None
    odonato_online: bool = False
    pending_queries: int = 0
    bt_speaker_connected: bool = False
    bt_speaker_name: str = ""
    volume_percent: int = 25
    shutdown_confirm: bool = False


class IDisplayService(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def render(self, state: DisplayState) -> None: ...
