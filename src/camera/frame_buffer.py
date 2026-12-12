"""Buffer acotado de frames que prioriza siempre el frame más reciente."""

import asyncio
from collections import deque
from typing import Deque, Optional

from src.interfaces.camera import FramePacket


class LatestFrameBuffer:
    """Cola circular acotada que descarta frames antiguos al saturarse."""

    def __init__(self, maxsize: int = 2) -> None:
        if maxsize < 1:
            raise ValueError("maxsize debe ser >= 1")
        self._maxsize = maxsize
        self._buffer: Deque[FramePacket] = deque(maxlen=maxsize)
        self._new_frame_event = asyncio.Event()
        self._captured_count = 0
        self._dropped_count = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def size(self) -> int:
        return len(self._buffer)

    @property
    def captured_count(self) -> int:
        return self._captured_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def push(self, frame: FramePacket) -> None:
        if len(self._buffer) >= self._maxsize:
            self._dropped_count += 1
        self._buffer.append(frame)
        self._captured_count += 1
        self._new_frame_event.set()

    def get_latest(self) -> Optional[FramePacket]:
        if not self._buffer:
            return None
        return self._buffer[-1]

    async def wait_latest(self, timeout_s: float = 2.0) -> Optional[FramePacket]:
        latest = self.get_latest()
        if latest is not None:
            return latest
        self._new_frame_event.clear()
        try:
            await asyncio.wait_for(self._new_frame_event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            return None
        return self.get_latest()

    def clear(self) -> None:
        self._buffer.clear()
        self._new_frame_event.clear()

