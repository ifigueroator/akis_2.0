"""Contratos de captura de vídeo (Fase 2)."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Optional, Protocol, Tuple


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    width: int
    height: int
    pixel_format: str
    data: bytes
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    source_device: str = ""
    npu_width: int = 0
    npu_height: int = 0
    npu_data: bytes = b""


class ICameraService(Protocol):
    name: str

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def get_latest_frame(self) -> Optional[FramePacket]: ...
    def resolution(self) -> Tuple[int, int]: ...
    def metrics(self) -> Dict[str, object]: ...
