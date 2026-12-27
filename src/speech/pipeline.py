"""Orquestador del pipeline de voz local (captura -> VAD -> wake word -> STT -> TTS)."""

import asyncio
import re
import time
from typing import Optional

from src.audio.turn_manager import TurnState, VoiceTurnManager
from src.audio.vad import EnergyVAD
from src.core.events import BoundedEventBus, Event, EventPriority
from src.core.errors import QueueFullError
from src.core.logging import get_logger
from src.interfaces.audio import IAudioCapture, ISTTEngine, ITTSEngine, IVoiceActivityDetector

logger = get_logger("speech.pipeline")


_SILENCE_CMD_RE = re.compile(
    r"^\s*(?:(?:robot|rod|robo|rode|rolo|rodo|robert|robote|rebote|akis)[\s,.:;-]+)?"
    r"(?:detente|guarda\s+silencio|silencio|espera|c[aá]llate|callate|cancela|para|basta|det[eé]n)"
    r"(?:\s+por\s+favor)?[\s!.?,]*$",
    re.IGNORECASE,
)
_HALLUCINATION_RE = re.compile(
    r"^\s*(?:[\(\[][^\)\]]{1,24}[\)\]]|subt[ií]tulos.*|gracias por ver.*|m[uú]sica)\s*$",
    re.IGNORECASE,
)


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
            pattern = r"\brobot\b|\b(robod|robop|robote|rebote|rob[oó]|roboto|robor|roda|rot|rod|rob|rolo|rodo|rode|robert|roo|rue|crobot|crod|cogod|grow-od|growod|pobot|popot|bobot|grotos|cropot|groot|crawad)\b"
        elif self.wake_word:
            pattern = rf"\b{re.escape(self.wake_word)}\b"
        else:
            pattern = ""
        self._wake_re = re.compile(pattern, re.IGNORECASE) if pattern else None
        self._last_interaction_ts: float = 0.0
        self._muted_until: float = 0.0
        self._last_spoken_norm: str = ""
        self._last_spoken_ts: float = 0.0
        self._task: Optional[asyncio.Task[None]] = None
        self._running = False

    def is_muted(self) -> bool:
        return time.monotonic() < self._muted_until

    @property
    def remote_peripherals_active(self) -> bool:
        return getattr(self, "_remote_peripherals_active", False)

    @remote_peripherals_active.setter
    def remote_peripherals_active(self, val: bool) -> None:
        self._remote_peripherals_active = bool(val)

    def _matches_wake_word(self, text: str) -> bool:
        if not self._wake_re:
            return True
        if self.is_muted():
            return bool(self._wake_re.search(text))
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
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self.tts.cancel()
        for comp in (self.tts, self.stt):
            stop_fn = getattr(comp, "stop", None)
            if callable(stop_fn):
                await stop_fn()
        close_vad = getattr(self.vad, "close", None)
        if callable(close_vad):
            await asyncio.to_thread(close_vad)
        await self.capture.stop()
        logger.info("VoicePipelineService detenido")

    async def speak_response(self, text: str) -> None:
        self.turns.set_speaking()
        clean_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", text.lower()).strip()
        if clean_norm:
            self._last_spoken_norm = clean_norm
            self._last_spoken_ts = time.monotonic()
        try:
            await self.tts.speak(text, interruptible=True)
            self._last_interaction_ts = time.monotonic()
            # Breve margen de drenado A2DP para no captar la cola de su propia voz sin perder respuestas inmediatas
            await asyncio.sleep(0.35)
        finally:
            if self.turns.state.value == "speaking":
                self.turns.set_idle()

    async def _publish(self, event: Event) -> None:
        try:
            await self.bus.publish(event)
        except QueueFullError:
            logger.warning("Cola de voz saturada; evento descartado: %s", event.topic)

    async def _loop(self) -> None:
        async for chunk in self.capture.stream_chunks():
            if not self._running:
                break
            if self.remote_peripherals_active:
                continue
            is_speech = await asyncio.to_thread(self.vad.is_speech, chunk, self.sample_rate)
            if self.turns.state == TurnState.SPEAKING and is_speech:
                # Evitar que el eco del parlante Bluetooth dispare barge-in sobre su propia voz
                if EnergyVAD.compute_rms(chunk) < 2400.0:
                    is_speech = False
            action = self.turns.feed_chunk(chunk, is_speech, chunk_duration_s=len(chunk) / (self.sample_rate * 2))

            if action.barge_in:
                await self.tts.cancel()
                await self._publish(Event(topic="VOICE_BARGE_IN", priority=EventPriority.HIGH))
            elif action.started_listening:
                await self._publish(Event(topic="VOICE_LISTENING", priority=EventPriority.HIGH))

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
                await self._publish(Event(topic="VOICE_UTTERANCE_CAPTURED", priority=EventPriority.HIGH))
                try:
                    text = await self.stt.transcribe(action.completed_utterance, self.sample_rate, "es")
                    if text and _HALLUCINATION_RE.match(text):
                        text = ""
                    heard_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", text.lower()).strip() if text else ""
                    has_explicit_wake = bool(text and self._wake_re and self._wake_re.search(text))
                    if text and self._last_spoken_norm and (time.monotonic() - self._last_spoken_ts) <= 10.0:
                        since_spoken = time.monotonic() - self._last_spoken_ts
                        if len(heard_norm) >= 8 and heard_norm in self._last_spoken_norm:
                            logger.debug("Eco propio descartado")
                            text = ""
                        elif (
                            since_spoken <= 1.8
                            and not has_explicit_wake
                            and len(heard_norm.split()) <= 2
                            and heard_norm not in {"si", "sí", "no"}
                        ):
                            logger.debug("Eco/ruido residual post-TTS descartado")
                            text = ""
                    if text and _SILENCE_CMD_RE.search(text):
                        logger.info("Modo silencio 15s activado por voz")
                        await self.tts.cancel()
                        self._muted_until = time.monotonic() + 15.0
                        self._last_interaction_ts = 0.0
                        await self._publish(
                            Event(
                                topic="VOICE_MUTED",
                                payload={"duration_s": 15.0, "text": text},
                                priority=EventPriority.HIGH,
                            )
                        )
                    elif text and self._matches_wake_word(text):
                        stripped = self._wake_re.sub("", text).strip(" ,.:;!?¿¡-") if self._wake_re else text.strip()
                        self._muted_until = 0.0
                        self._last_interaction_ts = time.monotonic()
                        if not stripped:
                            logger.info(f"Wake-word sola detectada ('{text}'); esperando pregunta")
                            await self._publish(Event(topic="VOICE_LISTENING", priority=EventPriority.HIGH))
                        elif (
                            not has_explicit_wake
                            and len(heard_norm.split()) == 1
                            and heard_norm not in {"si", "sí", "no", "ok", "claro", "dale", "bueno"}
                        ):
                            logger.debug("Palabra suelta ignorada en seguimiento")
                            await self._publish(
                                Event(topic="VOICE_IGNORED", payload={"text": text}, priority=EventPriority.HIGH)
                            )
                        else:
                            logger.debug("STT activado")
                            await self._publish(
                                Event(
                                    topic="VOICE_TRANSCRIBED",
                                    payload={"text": text},
                                    priority=EventPriority.HIGH,
                                )
                            )
                    elif text:
                        logger.debug("Frase ignorada sin wake word")
                        await self._publish(
                            Event(
                                topic="VOICE_IGNORED",
                                payload={"text": text},
                                priority=EventPriority.HIGH,
                            )
                        )
                    else:
                        await self._publish(
                            Event(topic="VOICE_IGNORED", payload={"text": ""}, priority=EventPriority.HIGH)
                        )
                except Exception as exc:
                    logger.error(f"Error en STT: {exc}")
                    await self._publish(
                        Event(topic="VOICE_IGNORED", payload={"text": ""}, priority=EventPriority.HIGH)
                    )
                finally:
                    self.turns.set_idle()
