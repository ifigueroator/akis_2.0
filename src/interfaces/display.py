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
    TouchButton(id="proactive_toggle", label="PROACTIVO", x1=336, y1=48, x2=466, y2=80),
    TouchButton(id="thumb_up", label="BIEN", x1=16, y1=110, x2=76, y2=170),
    TouchButton(id="thumb_down", label="MAL", x1=404, y1=110, x2=464, y2=170),
    TouchButton(id="vol_down", label="- VOL", x1=22, y1=260, x2=106, y2=300),
    TouchButton(id="vol_up", label="+ VOL", x1=214, y1=260, x2=298, y2=300),
    TouchButton(id="power", label="APAGAR", x1=344, y1=260, x2=458, y2=300),
)

_FINGER_HITBOXES: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("proactive_toggle", 324, 42, 479, 92),
    ("thumb_up", 0, 95, 92, 188),
    ("thumb_down", 388, 95, 479, 188),
    ("vol_down", 0, 244, 122, 319),
    ("vol_up", 198, 244, 314, 319),
    ("power", 330, 244, 479, 319),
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
    response_source: str = ""
    feedback_state: str = ""
    proactive_enabled: bool = False


class IDisplayService(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def render(self, state: DisplayState) -> None: ...
