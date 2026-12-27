"""Contratos de pantalla TFT ILI9488 no bloqueante (Fase 10)."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol, Tuple


class DisplayMode(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    VISION = "vision"
    GALLERY = "gallery"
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
    TouchButton(id="photos", label="FOTOS", x1=14, y1=48, x2=104, y2=80),
    TouchButton(id="proactive_toggle", label="PROACTIVO", x1=336, y1=48, x2=466, y2=80),
    TouchButton(id="thumb_up", label="BIEN", x1=16, y1=110, x2=76, y2=170),
    TouchButton(id="thumb_down", label="MAL", x1=404, y1=110, x2=464, y2=170),
    TouchButton(id="vol_down", label="- VOL", x1=22, y1=260, x2=106, y2=300),
    TouchButton(id="vol_up", label="+ VOL", x1=214, y1=260, x2=298, y2=300),
    TouchButton(id="power", label="APAGAR", x1=344, y1=260, x2=458, y2=300),
)

GALLERY_BUTTONS: Tuple[TouchButton, ...] = (
    TouchButton(id="gallery_prev", label="< ANT", x1=16, y1=260, x2=118, y2=302),
    TouchButton(id="gallery_delete", label="BORRAR", x1=132, y1=260, x2=234, y2=302),
    TouchButton(id="gallery_next", label="SIG >", x1=248, y1=260, x2=350, y2=302),
    TouchButton(id="gallery_close", label="VOLVER", x1=364, y1=260, x2=464, y2=302),
)

_FINGER_HITBOXES: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("photos", 0, 42, 118, 92),
    ("proactive_toggle", 324, 42, 479, 92),
    ("thumb_up", 0, 95, 92, 188),
    ("thumb_down", 388, 95, 479, 188),
    ("vol_down", 0, 244, 122, 319),
    ("vol_up", 198, 244, 314, 319),
    ("power", 330, 244, 479, 319),
)

_GALLERY_HITBOXES: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("gallery_prev", 0, 244, 125, 319),
    ("gallery_delete", 126, 244, 241, 319),
    ("gallery_next", 242, 244, 357, 319),
    ("gallery_close", 358, 244, 479, 319),
)


def hit_test_touch_button(x: int, y: int, *, mode: DisplayMode = DisplayMode.IDLE) -> Optional[str]:
    """Devuelve el id del botón táctil en (x, y) según el modo de pantalla, o None."""
    boxes = _GALLERY_HITBOXES if mode == DisplayMode.GALLERY else _FINGER_HITBOXES
    for btn_id, x1, y1, x2, y2 in boxes:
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
    wifi_connected: bool = False
    wifi_ssid: str = ""
    wifi_signal: int = 0
    volume_percent: int = 25
    shutdown_confirm: bool = False
    response_source: str = ""
    feedback_state: str = ""
    proactive_enabled: bool = False
    remote_in_use: bool = False
    gallery_image_path: Optional[str] = None
    gallery_index: int = 0
    gallery_total: int = 0


class IDisplayService(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def render(self, state: DisplayState) -> None: ...
