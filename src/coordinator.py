"""Coordinador interactivo en vivo: voz, visión NPU, biometría, conversación y pantalla."""

import asyncio
import re
from typing import Any, Dict, Optional
import numpy as np

from src.biometrics import BiometricMatcher, FaceApiExtractor, PassiveLivenessEvaluator
from src.biometrics.session import IdentitySessionManager
from src.camera import GStreamerCameraService
from src.cognitive import ConversationOrchestrator
from src.core.events import BoundedEventBus, Event
from src.core.logging import get_logger
from src.display import DisplayService
from src.interfaces.biometrics import IdentityState
from src.interfaces.display import DisplayMode, DisplayState
from src.memory import AkisCacheDB
from src.odonato_client import BiometricSyncService
from src.routines import ReminderService, RoutineManager
from src.speech import VoicePipelineService
from src.vision import FaceQualityAssessor, RetinaFaceRKNNDetector

logger = get_logger("core.coordinator")

_PENDING_QUERY_RE = re.compile(
    r"\b(qu[eé]\s+preguntas|cu[aá]les\s+(?:fueron|son)\s+(?:las\s+)?preguntas|preguntas\s+pendientes|qu[eé]\s+est[aá]s\s+buscando|en\s+b[uú]squeda)\b",
    re.IGNORECASE,
)


def _build_chime_pcm(sample_rate: int = 16000) -> bytes:
    """Genera un tono corto y suave (120 ms) para confirmar que AKIS escuchó."""
    dur_s = 0.06
    n = int(sample_rate * dur_s)
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    env = np.sin(np.pi * t / dur_s)
    tone1 = np.sin(2.0 * np.pi * 660.0 * t) * env * 3500.0
    tone2 = np.sin(2.0 * np.pi * 880.0 * t) * env * 3500.0
    return np.concatenate([tone1, tone2]).astype(np.int16).tobytes()


class AkisInteractiveCoordinator:
    """Conecta eventos de voz, visión NPU, conversación híbrida y pantalla sin bloquear."""

    def __init__(
        self,
        *,
        bus: BoundedEventBus,
        orchestrator: ConversationOrchestrator,
        display: DisplayService,
        sessions: IdentitySessionManager,
        cache: AkisCacheDB,
        sync_svc: BiometricSyncService,
        routines: RoutineManager,
        reminders: ReminderService,
        voice: Optional[VoicePipelineService] = None,
        camera: Optional[GStreamerCameraService] = None,
        detector: Optional[RetinaFaceRKNNDetector] = None,
        face_extractor: Optional[FaceApiExtractor] = None,
        quality: Optional[FaceQualityAssessor] = None,
        liveness: Optional[PassiveLivenessEvaluator] = None,
        matcher: Optional[BiometricMatcher] = None,
        vision_interval_s: float = 3.0,
    ) -> None:
        self.bus = bus
        self.orchestrator = orchestrator
        self.display = display
        self.sessions = sessions
        self.cache = cache
        self.sync_svc = sync_svc
        self.routines = routines
        self.reminders = reminders
        self.voice = voice
        self.camera = camera
        self.detector = detector
        self.face_extractor = face_extractor
        self.quality = quality or FaceQualityAssessor()
        self.liveness = liveness or PassiveLivenessEvaluator()
        self.matcher = matcher or BiometricMatcher()
        self.vision_interval_s = vision_interval_s

        self._vision_task: Optional[asyncio.Task[None]] = None
        self._reminder_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._turn_lock = asyncio.Lock()
        self._ack_chime = _build_chime_pcm(16000)

        self.bus.subscribe("VOICE_UTTERANCE_CAPTURED", self._on_utterance_captured)
        self.bus.subscribe("VOICE_TRANSCRIBED", self._on_voice_transcribed)
        self.bus.subscribe("VOICE_IGNORED", self._on_voice_ignored)
        self.bus.subscribe("VOICE_BARGE_IN", self._on_barge_in)
        self.bus.subscribe("REMOTE_QUERY_COMPLETED", self._on_remote_completed)
        self.bus.subscribe("REMOTE_QUERY_FAILED", self._on_remote_failed)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.detector is not None:
            await asyncio.to_thread(self.detector.load)
        if self.face_extractor is not None:
            await self.face_extractor.start()
        if self.voice is not None:
            await self.voice.start()
            preload_fn = getattr(self.voice.tts, "preload_phrases", None)
            if callable(preload_fn):
                asyncio.create_task(
                    preload_fn(
                        [
                            "¡Hola! Estoy listo para ayudarte.",
                            "¡Hola, Iván! Estoy listo para ayudarte.",
                            "Perfecto, voy a consultar al servidor central Odonato y te aviso en cuanto tenga la respuesta.",
                            "¿Quieres que le consulte al servidor central Odonato para darte una respuesta más completa?",
                            "En este momento no tengo conexión con el servidor central Odonato, pero puedo seguir ayudándote localmente.",
                            "No tienes preguntas pendientes en búsqueda en este momento.",
                            "¿Está bien esta respuesta?",
                            "Perfecto, quedo atento a tu próxima pregunta.",
                            "¿Quieres que busque más información en Odonato?",
                        ]
                    ),
                    name="akis-tts-preload",
                )
        if self.camera is not None:
            self._vision_task = asyncio.create_task(self._vision_loop(), name="akis-vision-loop")
        self._reminder_task = asyncio.create_task(self._reminder_loop(), name="akis-reminder-loop")
        await self._update_display(DisplayMode.IDLE, "Listo para conversar")
        logger.info("AkisInteractiveCoordinator activo")

    async def stop(self) -> None:
        self._running = False
        for task in (self._vision_task, self._reminder_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._vision_task = None
        self._reminder_task = None
        if self.voice is not None:
            await self.voice.stop()
        if self.face_extractor is not None:
            await self.face_extractor.stop()
        if self.detector is not None:
            self.detector.close()

    async def handle_user_text(self, text: str, *, speak: bool = True) -> Dict[str, Any]:
        """Procesa un turno de usuario (desde voz o HTTP /akis/chat) y opcionalmente lo habla."""
        async with self._turn_lock:
            sess = self.sessions.current_session()
            if sess and sess.person_id:
                self.routines.record_activity(sess.person_id)

            await self._update_display(DisplayMode.THINKING, text[:42])
            if _PENDING_QUERY_RE.search(text):
                reply = self._format_pending_questions(sess.person_id if sess else "guest")
                source = "local"
                task_id = None
                if speak and self.voice is not None:
                    await self._update_display(DisplayMode.SPEAKING, reply[:42])
                    try:
                        await self.voice.speak_response(reply)
                    except Exception as exc:
                        logger.warning(f"Error en TTS al responder: {exc}")
            elif speak and self.voice is not None:
                sentence_q: asyncio.Queue[Optional[str]] = asyncio.Queue()
                streamed_any = False

                async def _enqueue_sentence(sentence: str) -> None:
                    nonlocal streamed_any
                    streamed_any = True
                    await sentence_q.put(sentence)

                async def _speaker_worker() -> None:
                    while True:
                        item = await sentence_q.get()
                        if item is None:
                            break
                        await self._update_display(DisplayMode.SPEAKING, item[:42])
                        try:
                            await self.voice.speak_response(item)
                        except Exception as exc:
                            logger.warning(f"Error en TTS streaming al responder: {exc}")

                speaker_task = asyncio.create_task(_speaker_worker(), name="akis-tts-stream")
                try:
                    result = await self.orchestrator.handle_user_turn(
                        text,
                        sess,
                        on_sentence=_enqueue_sentence,
                    )
                    reply = result.immediate_text
                    source = result.source
                    task_id = result.remote_task_id
                    if not streamed_any and reply:
                        await sentence_q.put(reply)
                    if result.ask_feedback:
                        await sentence_q.put("¿Está bien esta respuesta?")
                finally:
                    await sentence_q.put(None)
                    await speaker_task
            else:
                result = await self.orchestrator.handle_user_turn(text, sess)
                reply = result.immediate_text
                source = result.source
                task_id = result.remote_task_id

            if source == "delegated_async":
                await self._update_display(DisplayMode.THINKING, "Preguntando a Odonato...")
            else:
                await self._update_display(DisplayMode.IDLE, "")

            return {
                "reply": reply,
                "source": source,
                "remote_task_id": task_id,
                "user": sess.display_name if sess else "Invitado",
            }

    def _format_pending_questions(self, person_id: str) -> str:
        pending = self.orchestrator.remote_tasks.pending_records(person_id=person_id)
        if not pending:
            return "No tienes preguntas pendientes en búsqueda en este momento."
        items = "; ".join(f"{idx}. {r.prompt}" for idx, r in enumerate(pending, start=1))
        label = "pregunta en búsqueda" if len(pending) == 1 else "preguntas en búsqueda"
        return f"Tienes {len(pending)} {label}: {items}"

    async def _on_utterance_captured(self, _ev: Event) -> None:
        """Feedback inmediato (<150 ms) para confirmar al usuario que AKIS escuchó."""
        async def _notify() -> None:
            await self._update_display(DisplayMode.THINKING, "Escuché, procesando...")
            if self.voice is not None and hasattr(self.voice.tts, "play_raw"):
                try:
                    await self.voice.tts.play_raw(self._ack_chime, 16000)
                except Exception:
                    pass

        asyncio.create_task(_notify(), name="akis-ack-chime")

    async def _on_voice_transcribed(self, ev: Event) -> None:
        text = str(ev.payload.get("text", "")).strip()
        if text:
            asyncio.create_task(self.handle_user_text(text, speak=True), name="akis-voice-turn")

    async def _on_voice_ignored(self, _ev: Event) -> None:
        if not self._turn_lock.locked():
            await self._update_display(DisplayMode.IDLE, "Listo para conversar")

    async def _on_barge_in(self, _ev: Event) -> None:
        await self._update_display(DisplayMode.LISTENING, "Te escucho...")

    async def _on_remote_completed(self, ev: Event) -> None:
        text = str(ev.payload.get("text", "")).strip()
        if not text:
            return

        async def _announce() -> None:
            full_msg = f"Odonato responde que {text}"
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", full_msg) if s.strip()]
            if not sentences:
                sentences = [full_msg]
            for sentence in sentences:
                await self._update_display(DisplayMode.SPEAKING, sentence[:42])
                if self.voice is not None:
                    try:
                        await self.voice.speak_response(sentence)
                    except Exception as exc:
                        logger.warning(f"Error hablando respuesta remota: {exc}")
                        break
            await self._update_display(DisplayMode.IDLE, "")

        asyncio.create_task(_announce(), name="akis-remote-announce")

    async def _on_remote_failed(self, _ev: Event) -> None:
        msg = "No pude completar la consulta con Odonato por falta de conexión."
        await self._update_display(DisplayMode.OFFLINE, msg[:42])
        if self.voice is not None:
            try:
                await self.voice.speak_response(msg)
            except Exception:
                pass
        await self._update_display(DisplayMode.IDLE, "")

    async def _update_display(self, mode: DisplayMode, subtitle: str) -> None:
        sess = self.sessions.current_session()
        pending_count = self.orchestrator.remote_tasks.pending_count()
        effective_sub = subtitle
        if pending_count > 0 and mode in (DisplayMode.IDLE, DisplayMode.THINKING):
            effective_sub = f"Esperando a Odonato ({pending_count})"
        await self.display.render(
            DisplayState(
                mode=mode,
                title="AKIS 2.0",
                subtitle=effective_sub,
                user_label=sess.display_name if sess else None,
                odonato_online=self.sync_svc.is_online,
                pending_queries=pending_count,
            )
        )

    async def _vision_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self.vision_interval_s)
                if self._turn_lock.locked():
                    continue
                if not self.camera or not self.detector or not self.detector.is_ready:
                    continue
                if self.sessions.current_session() is not None:
                    continue

                frame = await self.camera.get_latest_frame()
                if frame is None or not frame.npu_data:
                    continue

                dets = self.detector.detect(frame.npu_data, frame.width, frame.height)
                if not dets:
                    continue

                det = dets[0]
                if det.confidence < 0.75:
                    continue
                q = self.quality.assess(frame.data, frame.width, frame.height, det.bbox)
                if not q.passed:
                    continue
                live_ok = self.liveness.evaluate_sync(frame.data, frame.width, frame.height, det)
                if not live_ok or not self.face_extractor or not self.face_extractor.is_ready:
                    continue

                emb = await self.face_extractor.extract(frame.data, frame.width, frame.height)
                if emb is None:
                    logger.info(f"Visión: rostro conf={det.confidence} bbox={det.bbox} pero face_api no extrajo descriptor")
                    continue

                gallery = await self.cache.load_active_gallery()
                decision = self.matcher.identify(emb, gallery, quality_ok=True, liveness_verified=True)
                if decision.state == IdentityState.KNOWN:
                    sess = await self.sessions.apply_decision(decision)
                    if sess:
                        logger.info(f"Usuario reconocido: {sess.display_name} (score={decision.score})")
                        await self._update_display(DisplayMode.IDLE, f"Hola {sess.display_name}")
                else:
                    logger.info(f"Visión: sin coincidencia ({decision.state.value}, score={decision.score})")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(f"Ciclo visión: {exc}")

    async def _reminder_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(30.0)
                sess = self.sessions.current_session()
                if not sess or not sess.person_id:
                    continue
                due = await self.reminders.check_due_reminders(sess.person_id)
                for item in due:
                    msg = f"Recordatorio: {item.title}"
                    await self._update_display(DisplayMode.ALERT, msg)
                    if self.voice is not None:
                        await self.voice.speak_response(msg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(f"Ciclo recordatorios: {exc}")
