"""Gestión de turnos conversacionales por voz e interrupción (barge-in)."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional


class TurnState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"


@dataclass(frozen=True)
class TurnAction:
    barge_in: bool = False
    completed_utterance: Optional[bytes] = None
    started_listening: bool = False


class VoiceTurnManager:
    """Controla inicio/fin de frase por VAD y cancelación ante interrupción del usuario."""

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_timeout_s: float = 0.50,
        min_speech_s: float = 0.25,
        max_utterance_s: float = 12.0,
        barge_in_frames: int = 3,
        pre_roll_chunks: int = 20,
    ) -> None:
        self.sample_rate = sample_rate
        self.silence_timeout_s = silence_timeout_s
        self.min_speech_bytes = int(sample_rate * 2 * min_speech_s)
        self.max_utterance_bytes = int(sample_rate * 2 * max_utterance_s)
        self.barge_in_frames = barge_in_frames

        self.state = TurnState.IDLE
        self._buffer = bytearray()
        self._pre_roll: Deque[bytes] = deque(maxlen=max(0, pre_roll_chunks))
        self._silence_elapsed_s = 0.0
        self._speaking_speech_streak = 0

    def set_processing(self) -> None:
        self.state = TurnState.PROCESSING
        self._buffer.clear()
        self._silence_elapsed_s = 0.0
        self._speaking_speech_streak = 0

    def set_speaking(self) -> None:
        self.state = TurnState.SPEAKING
        self._speaking_speech_streak = 0

    def set_idle(self) -> None:
        self.state = TurnState.IDLE
        self._buffer.clear()
        self._pre_roll.clear()
        self._silence_elapsed_s = 0.0
        self._speaking_speech_streak = 0

    def feed_chunk(self, pcm_chunk: bytes, is_speech: bool, chunk_duration_s: float = 0.03) -> TurnAction:
        """Procesa un chunk PCM16 y retorna si hubo barge-in o si terminó una frase."""
        if self.state == TurnState.SPEAKING:
            if is_speech:
                self._speaking_speech_streak += 1
                if self._speaking_speech_streak >= self.barge_in_frames:
                    self.state = TurnState.LISTENING
                    self._buffer = bytearray(pcm_chunk)
                    self._silence_elapsed_s = 0.0
                    self._speaking_speech_streak = 0
                    return TurnAction(barge_in=True)
            else:
                self._speaking_speech_streak = 0
            return TurnAction()

        if self.state == TurnState.PROCESSING:
            return TurnAction()

        if self.state == TurnState.IDLE:
            if is_speech:
                self.state = TurnState.LISTENING
                self._buffer = bytearray(b"".join(self._pre_roll))
                self._buffer.extend(pcm_chunk)
                self._pre_roll.clear()
                self._silence_elapsed_s = 0.0
                return TurnAction(started_listening=True)
            self._pre_roll.append(pcm_chunk)
            return TurnAction()

        # Estado LISTENING
        self._buffer.extend(pcm_chunk)
        if is_speech:
            self._silence_elapsed_s = 0.0
        else:
            self._silence_elapsed_s += chunk_duration_s

        if self._silence_elapsed_s >= self.silence_timeout_s or len(self._buffer) >= self.max_utterance_bytes:
            audio = bytes(self._buffer)
            self._buffer.clear()
            self._silence_elapsed_s = 0.0
            if len(audio) >= self.min_speech_bytes:
                self.state = TurnState.PROCESSING
                return TurnAction(completed_utterance=audio)
            self.state = TurnState.IDLE

        return TurnAction()

