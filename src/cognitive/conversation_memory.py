"""Memoria de corto plazo acotada por sesión de conversación."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List


@dataclass(frozen=True)
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str


class ShortTermMemory:
    """Mantiene los últimos N turnos de la conversación activa sin crecimiento ilimitado."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._turns: Deque[ChatTurn] = deque(maxlen=max_turns)

    def add_user(self, text: str) -> None:
        if text.strip():
            self._turns.append(ChatTurn(role="user", content=text.strip()))

    def add_assistant(self, text: str) -> None:
        if text.strip():
            self._turns.append(ChatTurn(role="assistant", content=text.strip()))

    def as_messages(self) -> List[Dict[str, str]]:
        return [{"role": t.role, "content": t.content} for t in self._turns]

    def clear(self) -> None:
        self._turns.clear()

