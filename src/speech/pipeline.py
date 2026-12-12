"""Orquestador del pipeline de voz local (captura -> VAD -> wake word -> STT -> TTS)."""

import asyncio
import re
import time
from typing import Optional

from src.audio.turn_manager import VoiceTurnManager
from src.core.events import BoundedEventBus, Event, EventPriority
from src.core.logging import get_logger
from src.interfaces.audio import IAudioCapture, ISTTEngine, ITTSEngine, IVoiceActivityDetector

logger = get_logger("speech.pipeline")


class VoicePipelineService:
    """Conecta captura, VAD, turnos, wake word, STT y TTS con soporte de interrupción."""

    name = "voice_pipeline"

    def __init__(
        self,
        capture: IAudioCapture,
        vad: IVoiceActivityDetector,
        turns: VoiceTurnManager,
        stt: ISTTEngine,
        tts: ITTSEngine,
        bus: BoundedEventBus,
        sample_rate: int = 16000,
        wake_word: str = "robot",
        followup_window_s: float = 8.0,
    ) -> None:
        self.capture = capture
        self.vad = vad
        self.turns = turns
        self.stt = stt
        self.tts = tts
        self.bus = bus
        self.sample_rate = sample_rate
        self.wake_word = wake_word.strip().lower()
        self.followup_window_s = followup_window_s
        if self.wake_word == "robot":
            pattern = r"\b(robot|robod|robop|robote|rebote|rob[oó]|roboto|robor|roda|rot|rod|rob)\b"
        elif self.wake_word:
            pattern = rf"\b{re.escape(self.wake_word)}\b"
        else:
            pattern = ""
        self._wake_re = re.compile(pattern, re.IGNORECASE) if pattern else None
        self._last_interaction_ts: float = 0.0
        self._task: Optional[asyncio.Task[None]] = None
        self._running = False

    def _matches_wake_word(self, text: str) -> bool:
        if not self._wake_re:
            return True
        if time.monotonic() - self._last_interaction_ts <= self.followup_window_s:
            return True
        return bool(self._wake_re.search(text))

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        for comp in (self.stt, self.tts):
            start_fn = getattr(comp, "start", None)
            if callable(start_fn):
                await start_fn()
        await self.capture.start()
        self._task = asyncio.create_task(self._loop(), name="akis-voice-pipeline")
        logger.info(f"VoicePipelineService iniciado (wake_word='{self.wake_word}')")

    async def stop(self) -> None:
        self._running = False
        await self.tts.cancel()
        for comp in (self.tts, self.stt):
            stop_fn = getattr(comp, "stop", None)
            if callable(stop_fn):
                await stop_fn()
        await self.capture.stop()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("VoicePipelineService detenido")

    async def speak_response(self, text: str) -> None:
        self.turns.set_speaking()
        try:
            await self.tts.speak(text, interruptible=True)
            self._last_interaction_ts = time.monotonic()
        finally:
            if self.turns.state.value == "speaking":
                self.turns.set_idle()

    async def _loop(self) -> None:
        async for chunk in self.capture.stream_chunks():
            if not self._running:
                break
            is_speech = self.vad.is_speech(chunk, self.sample_rate)
            action = self.turns.feed_chunk(chunk, is_speech)

            if action.barge_in:
                await self.tts.cancel()
                await self.bus.publish(Event(topic="VOICE_BARGE_IN", priority=EventPriority.HIGH))

            if action.completed_utterance:
                gate_fn = getattr(self.vad, "has_speech_content", None)
                min_voiced_s = min(0.15, max(0.03, self.turns.min_speech_bytes / (self.sample_rate * 2) * 0.6))
                if callable(gate_fn) and not gate_fn(
                    action.completed_utterance,
                    self.sample_rate,
                    min_voiced_s=min_voiced_s,
                ):
                    logger.debug("Utterance descartada por compuerta acústica previa a Whisper")
                    self.turns.set_idle()
                    continue
                await self.bus.publish(Event(topic="VOICE_UTTERANCE_CAPTURED", priority=EventPriority.HIGH))
                try:
                    text = await self.stt.transcribe(action.completed_utterance, self.sample_rate, "es")
                    if text and self._matches_wake_word(text):
                        logger.info(f"STT activado ('{self.wake_word}'): {text}")
                        self._last_interaction_ts = time.monotonic()
                        await self.bus.publish(
                            Event(
                                topic="VOICE_TRANSCRIBED",
                                payload={"text": text},
                                priority=EventPriority.HIGH,
                            )
                        )
                    elif text:
                        logger.info(f"Frase ignorada sin palabra '{self.wake_word}': {text}")
                        await self.bus.publish(
                            Event(
                                topic="VOICE_IGNORED",
                                payload={"text": text},
                                priority=EventPriority.HIGH,
                            )
                        )
                    else:
                        await self.bus.publish(
                            Event(topic="VOICE_IGNORED", payload={"text": ""}, priority=EventPriority.HIGH)
                        )
                except Exception as exc:
                    logger.error(f"Error en STT: {exc}")
                    await self.bus.publish(
                        Event(topic="VOICE_IGNORED", payload={"text": ""}, priority=EventPriority.HIGH)
                    )
                finally:
                    self.turns.set_idle()
