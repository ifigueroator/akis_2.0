import asyncio
from typing import AsyncIterator

import numpy as np

from src.audio.turn_manager import VoiceTurnManager
from src.audio.vad import EnergyVAD
from src.core.events import BoundedEventBus, Event
from src.speech.pipeline import VoicePipelineService


class _FakeCapture:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def stream_chunks(self) -> AsyncIterator[bytes]:
        for c in self._chunks:
            yield c
            await asyncio.sleep(0.005)


class _FakeSTT:
    async def transcribe(self, audio_pcm: bytes, sample_rate: int = 16000, language: str = "es") -> str:
        return "Robot recuerda mi pastilla"


class _FakeTTS:
    def __init__(self) -> None:
        self.cancelled = False

    async def speak(self, text: str, *, interruptible: bool = True) -> None:
        return None

    async def cancel(self) -> None:
        self.cancelled = True

    def is_speaking(self) -> bool:
        return False


async def test_voice_pipeline_publishes_transcribed_and_barge_in() -> None:
    speech = np.full(480, 1200, dtype=np.int16).tobytes()
    silence = np.full(480, 5, dtype=np.int16).tobytes()
    chunks = [speech, speech, silence, silence, silence, silence]

    bus = BoundedEventBus(maxsize=16)
    received: list[Event] = []

    async def on_text(ev: Event) -> None:
        received.append(ev)

    bus.subscribe("VOICE_TRANSCRIBED", on_text)
    await bus.start()

    turns = VoiceTurnManager(sample_rate=16000, silence_timeout_s=0.10, min_speech_s=0.05)
    pipe = VoicePipelineService(
        capture=_FakeCapture(chunks),
        vad=EnergyVAD(rms_threshold=400.0),
        turns=turns,
        stt=_FakeSTT(),
        tts=_FakeTTS(),
        bus=bus,
    )
    await pipe.start()
    await asyncio.sleep(0.15)
    await pipe.stop()
    await bus.stop()

    assert len(received) == 1
    assert received[0].payload["text"] == "Robot recuerda mi pastilla"


async def test_voice_pipeline_ignores_speech_without_wake_word() -> None:
    speech = np.full(480, 1200, dtype=np.int16).tobytes()
    silence = np.full(480, 5, dtype=np.int16).tobytes()
    chunks = [speech, speech, silence, silence, silence, silence]

    bus = BoundedEventBus(maxsize=16)
    received: list[Event] = []
    bus.subscribe("VOICE_TRANSCRIBED", lambda ev: received.append(ev))
    await bus.start()

    class _NoWakeSTT:
        async def transcribe(self, audio_pcm: bytes, sample_rate: int = 16000, language: str = "es") -> str:
            return "qué buen día hace hoy"

    turns = VoiceTurnManager(sample_rate=16000, silence_timeout_s=0.10, min_speech_s=0.05)
    pipe = VoicePipelineService(
        capture=_FakeCapture(chunks),
        vad=EnergyVAD(rms_threshold=400.0),
        turns=turns,
        stt=_NoWakeSTT(),
        tts=_FakeTTS(),
        bus=bus,
        wake_word="robot",
        followup_window_s=8.0,
    )
    await pipe.start()
    await asyncio.sleep(0.15)
    await pipe.stop()
    await bus.stop()

    assert received == []

