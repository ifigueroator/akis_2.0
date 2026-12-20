"""Contratos de pantalla TFT ILI9488 no bloqueante (Fase 10)."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol


class DisplayMode(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ALERT = "alert"
    OFFLINE = "offline"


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


class IDisplayService(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def render(self, state: DisplayState) -> None: ...

