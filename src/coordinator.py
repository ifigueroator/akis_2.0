from pathlib import Path
"""Coordinador interactivo en vivo: voz, visión NPU, biometría, conversación y pantalla."""

import asyncio
import re
import time
from typing import Any, Dict, List, Optional
import numpy as np

from src.biometrics import BiometricMatcher, FaceApiExtractor, PassiveLivenessEvaluator
from src.biometrics.session import ActiveSession, IdentitySessionManager
from src.camera import GStreamerCameraService
from src.cognitive import ConversationOrchestrator
from src.cognitive.proactive import ProactiveCompanion
from src.cognitive.orchestrator import _LEADING_WAKE_RE
from src.cognitive.recall import _RECALL_RE, _REMEMBER_RE
from src.core.events import BoundedEventBus, Event
from src.core.logging import get_logger
from src.display import DisplayService
from src.interfaces.biometrics import IdentityState
from src.interfaces.display import DisplayMode, DisplayState, hit_test_touch_button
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
_RESUME_RE = re.compile(
    r"^\s*(?:robot[\s,]*)?(?:contin[uú]a|sigue(?:\s+con\s+eso)?|retoma(?:\s+eso)?|termina\s+de\s+decir)[\s!.]*$",
    re.IGNORECASE,
)
_REMINDER_READ_RE = re.compile(
    r"\b(?:(?:qu[eé]|cu[aá]les?|algun[oa]?|alg[uú]n)\s+(?:son\s+(?:mis\s+)?)?recordatorios?"
    r"|(?:tuve|ten[ií]a|tengo|tendr[eé]|hay)\s+(?:o\s+(?:tuve|ten[ií]a|tengo|tendr[eé])\s+)?(?:alg[uú]n|algunos|mis)?\s*recordatorios?"
    r"|lee\s+(?:el\s+|los\s+)?recordatorios?)\b",
    re.IGNORECASE,
)
_PROACTIVE_ON_RE = re.compile(
    r"\b(?:activa|enciende|habilita|pon)\s+(?:el\s+)?modo\s+proactivo\b",
    re.IGNORECASE,
)
_PROACTIVE_OFF_RE = re.compile(
    r"\b(?:desactiva|apaga|deshabilita|quita)\s+(?:el\s+)?modo\s+proactivo\b",
    re.IGNORECASE,
)
_VISION_QUERY_RE = re.compile(
    r"(?:qu[eé]\s+(?:tengo\s+(?:atr[aá]s|detr[aá]s|en\s+(?:la|mi|las|mis)\s+manos?)|hay\s+(?:atr[aá]s|detr[aá]s|frente)|ves(?:\s+frente)?|est[aá]s\s+(?:viendo|mirando)|objeto|es\s+esto|te\s+(?:muestro|estoy\s+mostrando)|dice\s+(?:este|el)\s+(?:papel|texto|frasco|cartel))|mira\s+(?:frente\s+a\s+ti|atr[aá]s|detr[aá]s)|descr[ií]be(?:me)?(?:\s+lo\s+que\s+ves)?|lee\s+(?:este|el)\s+(?:papel|texto))",
    re.IGNORECASE,
)
_VERIFY_ID_RE = re.compile(
    r"\b(?:verifica|confirma|autentica)\s+(?:mi\s+)?identidad\b|^\s*(?:robot[\s,]*)?soy\s+[a-záéíóúñ]{2,20}[\s.!]*$",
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
        vision_interval_s: float = 18.0,
    ) -> None:
        self.bus = bus
        self.orchestrator = orchestrator
        self.display = display
        self.sessions = sessions
        self.tablet_sessions = IdentitySessionManager(
            cache,
            session_ttl_s=getattr(sessions, "session_ttl_s", 120),
        )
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
        self._vision_wake_event = asyncio.Event()
        self._vision_lock = asyncio.Lock()
        self._vision_unknown_streak = 0
        self._vision_no_face_streak = 0
        self._reminder_task: Optional[asyncio.Task[None]] = None
        self._proactive_task: Optional[asyncio.Task[None]] = None
        self.proactive = ProactiveCompanion(enabled=False)
        self._mute_reset_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._turn_lock = asyncio.Lock()
        self._ack_chime = _build_chime_pcm(16000)
        self._filler_pcms: List[bytes] = []
        self._filler_sr: int = 22050
        self._filler_task: Optional[asyncio.Task[None]] = None
        self._active_sentence_q: Optional[asyncio.Queue[Optional[str]]] = None
        self._speech_cancelled = False
        self._interrupted_remainder: List[str] = []
        self._interrupted_at: float = 0.0
        self._interrupted_owner: Optional[tuple[Optional[str], Optional[str]]] = None
        self._bt_mac = "41:42:A9:69:89:2C"
        self._bt_name = "EC713"
        self._bt_connected = False
        self._bt_last_check = 0.0
        self._wifi_connected = False
        self._wifi_ssid = ""
        self._wifi_signal = 0
        self._wifi_last_check = 0.0
        self._tablet_mode: bool = False
        self._tablet_last_seen: float = 0.0
        self._tablet_last_jpeg: Optional[bytes] = None
        self._tablet_last_jpeg_ts: float = 0.0
        self._tablet_no_face_streak: int = 0
        self._tablet_last_reply_norm: str = ""
        self._tablet_last_reply_ts: float = 0.0
        self._volume_percent: int = 25
        self._shutdown_confirm_until: float = 0.0
        self._shutdown_reset_task: Optional[asyncio.Task[None]] = None
        self._last_display_mode: DisplayMode = DisplayMode.IDLE
        self._last_display_subtitle: str = ""
        self._last_response_source: str = ""
        self._last_feedback_state: str = ""
        self._last_turn_query: str = ""
        self._last_turn_reply: str = ""
        self._last_turn_user_id: Optional[str] = None
        self._last_turn_image_path: str = ""
        self._gallery_files: List[str] = []
        self._gallery_idx: int = 0
        self._vision_dir = Path("data/vision_captures")

        self.bus.subscribe("VOICE_LISTENING", self._on_voice_listening)
        self.bus.subscribe("VOICE_UTTERANCE_CAPTURED", self._on_utterance_captured)
        self.bus.subscribe("VOICE_TRANSCRIBED", self._on_voice_transcribed)
        self.bus.subscribe("VOICE_IGNORED", self._on_voice_ignored)
        self.bus.subscribe("VOICE_MUTED", self._on_voice_muted)
        self.bus.subscribe("VOICE_BARGE_IN", self._on_barge_in)
        self.bus.subscribe("REMOTE_QUERY_COMPLETED", self._on_remote_completed)
        self.bus.subscribe("REMOTE_QUERY_FAILED", self._on_remote_failed)
        self.bus.subscribe("TOUCH_TAP", self._on_touch_tap)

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
            synth_fn = getattr(self.voice.tts, "synthesize_raw", None)
            if callable(synth_fn):
                asyncio.create_task(self._preload_fillers(), name="akis-filler-preload")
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
                            "Hola, ya estoy activo. Estoy listo para comenzar.",
                        ]
                    ),
                    name="akis-tts-preload",
                )
            asyncio.create_task(self._speak_welcome(), name="akis-welcome-greeting")
        if self.camera is not None:
            self._vision_task = asyncio.create_task(self._vision_loop(), name="akis-vision-loop")
        try:
            saved_proactive = await self.cache.get_meta("proactive_enabled")
            if saved_proactive is not None:
                self.proactive.set_enabled(saved_proactive == "1")
        except Exception:
            pass
        self._reminder_task = asyncio.create_task(self._reminder_loop(), name="akis-reminder-loop")
        self._proactive_task = asyncio.create_task(self._proactive_loop(), name="akis-proactive-loop")
        await self._sync_volume_from_system()
        await self._refresh_bt_status(force=True)
        await self._update_display(DisplayMode.IDLE, "Listo para conversar")
        logger.info("AkisInteractiveCoordinator activo")

    async def stop(self) -> None:
        self._running = False
        for task in (self._vision_task, self._reminder_task, self._proactive_task, self._mute_reset_task, self._shutdown_reset_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._vision_task = None
        self._reminder_task = None
        self._proactive_task = None
        if self.voice is not None:
            await self.voice.stop()
        if self.face_extractor is not None:
            await self.face_extractor.stop()
        if self.detector is not None:
            self.detector.close()

    async def _speak_sentences(self, text: str) -> None:
        """Reproduce una respuesta frase por frase respetando interrupciones (barge-in)."""
        if self.voice is None or not text.strip():
            return
        self._speech_cancelled = False
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()] or [text]
        for sentence in sentences:
            if self._speech_cancelled:
                break
            await self._update_display(DisplayMode.SPEAKING, sentence[:42])
            try:
                await self.voice.speak_response(sentence)
            except Exception as exc:
                logger.warning(f"Error en TTS al responder: {exc}")
                break

    @staticmethod
    def _session_owner(sess: Optional[ActiveSession]) -> Optional[tuple[Optional[str], Optional[str]]]:
        if sess is None or not sess.person_id:
            return None
        return (sess.person_id, getattr(sess, "session_id", None))

    async def verify_current_user_1to1(self, expected_person_id: Optional[str] = None) -> Optional[ActiveSession]:
        """Ejecuta verificación facial 1:1 en vivo para elevar la sesión a AUTHENTICATED."""
        sess = self.sessions.current_session()
        target_id = expected_person_id or (sess.person_id if sess else None)
        if not target_id or not self.camera or not self.detector or not self.detector.is_ready:
            return None
        if not self.face_extractor or not self.face_extractor.is_ready:
            return None

        gallery = await self.cache.load_active_gallery()
        for attempt in range(6):
            if attempt > 0:
                await asyncio.sleep(0.2)
            frame = await self.camera.get_latest_frame()
            if frame is None or not frame.npu_data:
                continue
            dets = await asyncio.to_thread(self.detector.detect, frame.npu_data, frame.width, frame.height)
            if not dets or dets[0].confidence < 0.75:
                continue
            q = self.quality.assess(frame.data, frame.width, frame.height, dets[0].bbox)
            if not q.passed:
                continue
            if not self.liveness.evaluate_sync(frame.data, frame.width, frame.height, dets[0]):
                continue
            emb = await self.face_extractor.extract(frame.data, frame.width, frame.height)
            if emb is None:
                continue

            decision = self.matcher.verify(target_id, emb, gallery, quality_ok=True, liveness_verified=True)
            if decision.state != IdentityState.AUTHENTICATED:
                logger.info(f"Verificación 1:1 rechazada para {target_id} ({decision.state.value}, score={decision.score})")
                return None

            verified_sess = await self.sessions.apply_decision(decision)
            if verified_sess:
                logger.info(f"Identidad verificada 1:1 (AUTHENTICATED): {verified_sess.display_name} (score={decision.score})")
                try:
                    await self.orchestrator.bridge.outbox.enqueue(
                        "biometric_access_log",
                        {
                            "person_id": verified_sess.person_id,
                            "status": "AUTHENTICATED",
                            "score": float(decision.score or 0.0),
                            "liveness_verified": True,
                        },
                        person_id=verified_sess.person_id,
                    )
                except Exception:
                    pass
            return verified_sess

        logger.info(f"Verificación 1:1 sin descriptor facial tras 6 intentos para {target_id}")
        return None

    async def handle_user_text(
        self,
        text: str,
        *,
        speak: bool = True,
        use_live_camera_session: bool = True,
        session_override: Optional[ActiveSession] = None,
    ) -> Dict[str, Any]:
        """Procesa un turno de usuario (desde voz o HTTP /akis/chat) y opcionalmente lo habla."""
        t0 = time.perf_counter()
        async with self._turn_lock:
            if (
                use_live_camera_session
                and not self.is_tablet_mode()
                and self.sessions.current_session() is None
            ):
                try:
                    await asyncio.wait_for(self._run_vision_cycle_once(), timeout=1.5)
                except Exception:
                    pass
            sess = self.sessions.refresh_current() if use_live_camera_session else session_override
            clean_q = _LEADING_WAKE_RE.sub("", text).strip() or text.strip()
            if (
                use_live_camera_session
                and sess is not None
                and sess.person_id
                and sess.state == IdentityState.KNOWN
                and (_REMEMBER_RE.match(clean_q) or _RECALL_RE.search(clean_q))
            ):
                verified = await self.verify_current_user_1to1(sess.person_id)
                if verified is not None:
                    sess = verified
            owner = self._session_owner(sess)
            if self._interrupted_owner != owner:
                self._interrupted_remainder.clear()
                self._interrupted_owner = owner
            self.proactive.record_user_activity()
            if sess and sess.person_id and sess.state != IdentityState.UNKNOWN:
                self.routines.record_activity(sess.person_id)

            await self._update_display(DisplayMode.THINKING, text[:42])
            if (
                _RESUME_RE.match(text)
                and self._interrupted_remainder
                and self._interrupted_owner == owner
                and (time.monotonic() - self._interrupted_at) <= 120.0
            ):
                rem = list(self._interrupted_remainder)
                self._interrupted_remainder.clear()
                reply = " ".join(rem)
                source = "local"
                task_id = None
                if speak and self.voice is not None:
                    for s in rem:
                        await self._update_display(DisplayMode.SPEAKING, s[:42])
                        try:
                            await self.voice.speak_response(s)
                        except Exception:
                            break
            elif _PROACTIVE_ON_RE.search(text) or _PROACTIVE_OFF_RE.search(text):
                enable = bool(_PROACTIVE_ON_RE.search(text))
                await self._set_proactive_enabled(enable, speak=False)
                reply = "Modo proactivo activado. Conversaré contigo de vez en cuando si estás cerca." if enable else "Modo proactivo desactivado."
                source = "local"
                task_id = None
                if speak and self.voice is not None:
                    await self._speak_sentences(reply)
            elif use_live_camera_session and _VERIFY_ID_RE.search(text):
                verified = await self.verify_current_user_1to1(sess.person_id if sess else None)
                if verified is not None:
                    sess = verified
                    reply = f"Identidad verificada, {verified.display_name}. Ya puedes guardar recuerdos o revisar tu historial."
                else:
                    reply = "No pude verificar tu identidad todavía. Por favor mira de frente a la cámara e inténtalo de nuevo."
                source = "local"
                task_id = None
                if speak and self.voice is not None:
                    await self._speak_sentences(reply)
            elif (use_live_camera_session or self.is_tablet_mode()) and _VISION_QUERY_RE.search(clean_q):
                await self._update_display(DisplayMode.VISION, "Analizando imagen...")
                cap = await self._capture_and_save_vision_frame()
                if cap is None:
                    reply = "No pude capturar una imagen de la cámara en este momento."
                    source = "local"
                    self._last_turn_image_path = ""
                else:
                    img_path, img_b64 = cap
                    self._last_turn_image_path = img_path
                    remote_ai = getattr(self.orchestrator.remote_tasks, "remote_ai", None)
                    if self.orchestrator.is_odonato_online_fn() and remote_ai is not None:
                        try:
                            from src.interfaces.ai import AIRequest
                            vreq = AIRequest(
                                prompt=(
                                    f"El usuario pregunta frente a la cámara: '{clean_q}'. "
                                    "Describe con claridad y en español breve (máximo 2 o 3 frases) lo que ves en la imagen."
                                ),
                                system_prompt="Eres AKIS, un asistente visual amable. Describe únicamente lo que ves en la foto sin inventar.",
                                person_id=sess.person_id if sess else None,
                                images=(img_b64,),
                            )
                            vresp = await asyncio.wait_for(remote_ai.generate(vreq), timeout=20.0)
                            reply = (vresp.text or "").strip() or "No logré distinguir con claridad qué hay en la imagen."
                            source = "odonato"
                        except Exception as exc:
                            logger.warning(f"Error en visión Odonato: {exc}")
                            reply = "Tomé la foto, pero Odonato no pudo analizarla en este momento."
                            source = "local"
                    else:
                        reply = "Tomé la foto y la guardé, pero necesito conexión con Odonato para analizar imágenes."
                        source = "local"
                task_id = None
                if speak and self.voice is not None:
                    await self._speak_sentences(reply)
            elif _REMINDER_READ_RE.search(text):
                if sess is None or not sess.person_id or sess.state not in (IdentityState.KNOWN, IdentityState.AUTHENTICATED):
                    reply = "Para leer tus recordatorios personales necesito reconocerte primero frente a la cámara."
                else:
                    sched = await self.reminders.list_user_schedule(sess.person_id)
                    low_q = text.lower()
                    asks_past = any(w in low_q for w in ("tuve", "tenía", "tenia", "pasado", "pasados", "antes"))
                    asks_future = any(w in low_q for w in ("tengo", "tendré", "tendre", "próximo", "proximos", "hoy"))

                    def _fmt_items(items_list: list) -> str:
                        return "; ".join(
                            f"{d.title}" + (f" ({d.dosage_note})" if d.dosage_note else "") + f" a las {d.scheduled_hhmm}"
                            for d in items_list
                        )

                    sections: List[str] = []
                    active_now = sched["due"] + sched["upcoming"]
                    if (asks_future or not asks_past) and active_now:
                        sections.append(f"Pendientes o próximos: {_fmt_items(active_now)}")
                    if (asks_past or not asks_future or "tuve" in low_q or "tenía" in low_q or "tenia" in low_q) and sched["past"]:
                        sections.append(f"Ya pasados o avisados hoy: {_fmt_items(sched['past'])}")

                    if sections:
                        reply = ". ".join(sections) + "."
                    else:
                        reply = "No tienes recordatorios registrados para hoy."
                source = "local"
                task_id = None
                if speak and self.voice is not None:
                    await self._speak_sentences(reply)
            elif _PENDING_QUERY_RE.search(text):
                if sess is not None and sess.person_id:
                    reply = self._format_pending_questions(sess.person_id, getattr(sess, "session_id", None))
                else:
                    reply = self._format_pending_questions("guest", None)
                source = "local"
                task_id = None
                if speak and self.voice is not None:
                    await self._speak_sentences(reply)
            elif speak and self.voice is not None:
                sentence_q: asyncio.Queue[Optional[str]] = asyncio.Queue()
                self._active_sentence_q = sentence_q
                self._speech_cancelled = False
                streamed_any = False

                async def _enqueue_sentence(sentence: str) -> None:
                    nonlocal streamed_any
                    if self._speech_cancelled:
                        self._interrupted_remainder.append(sentence)
                        self._interrupted_at = time.monotonic()
                        self._interrupted_owner = owner
                        return
                    if not streamed_any:
                        await self._stop_filler()
                    streamed_any = True
                    await sentence_q.put(sentence)

                async def _speaker_worker() -> None:
                    while True:
                        item = await sentence_q.get()
                        if item is None:
                            break
                        if self._speech_cancelled:
                            if item != "¿Está bien esta respuesta?":
                                self._interrupted_remainder.append(item)
                                self._interrupted_at = time.monotonic()
                                self._interrupted_owner = owner
                            continue
                        await self._update_display(DisplayMode.SPEAKING, item[:42])
                        try:
                            await self.voice.speak_response(item)
                        except Exception as exc:
                            logger.warning(f"Error en TTS streaming al responder: {exc}")

                speaker_task = asyncio.create_task(_speaker_worker(), name="akis-tts-stream")
                try:
                    user_lbl = sess.display_name if sess else "Usuario"
                    will_hit_fast = (
                        self.orchestrator.fast_path.try_respond(
                            clean_q,
                            user_name=user_lbl,
                            is_odonato_online=self.orchestrator.is_odonato_online_fn(),
                        )
                        is not None
                    )
                    if (
                        not will_hit_fast
                        and self._filler_pcms
                        and self.orchestrator.is_odonato_online_fn()
                        and hasattr(self.voice.tts, "play_raw")
                    ):
                        import random
                        pcm = random.choice(self._filler_pcms)
                        self._filler_task = asyncio.create_task(
                            self.voice.tts.play_raw(pcm, self._filler_sr),
                            name="akis-odonato-filler",
                        )
                    result = await self.orchestrator.handle_user_turn(
                        text,
                        sess,
                        on_sentence=_enqueue_sentence,
                    )
                    reply = result.immediate_text
                    source = result.source
                    task_id = result.remote_task_id
                    if not self._speech_cancelled:
                        if not streamed_any and reply:
                            await self._stop_filler()
                            await sentence_q.put(reply)
                        if result.ask_feedback:
                            await sentence_q.put("¿Está bien esta respuesta?")
                finally:
                    await self._stop_filler()
                    self._active_sentence_q = None
                    await sentence_q.put(None)
                    await speaker_task
            else:
                result = await self.orchestrator.handle_user_turn(text, sess)
                reply = result.immediate_text
                source = result.source
                task_id = result.remote_task_id

            if not ((use_live_camera_session or self.is_tablet_mode()) and _VISION_QUERY_RE.search(clean_q)):
                self._last_turn_image_path = ""
            self._last_response_source = source
            self._last_feedback_state = ""
            self._last_turn_query = clean_q
            self._last_turn_reply = reply
            self._last_turn_user_id = sess.person_id if sess else None
            if source == "delegated_async":
                await self._update_display(DisplayMode.THINKING, "Preguntando a Odonato...")
            else:
                await self._update_display(DisplayMode.IDLE, "")

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                f"Turno completado source={source} task_id={task_id or '-'} latency_ms={elapsed_ms:.1f} user={sess.display_name if sess else 'Invitado'}"
            )
            return {
                "reply": reply,
                "source": source,
                "remote_task_id": task_id,
                "user": sess.display_name if sess else "Invitado",
            }

    def _format_pending_questions(self, person_id: str, session_id: Optional[str] = None) -> str:
        pending = self.orchestrator.remote_tasks.pending_records(person_id=person_id, session_id=session_id)
        if not pending:
            return "No tienes preguntas pendientes en búsqueda en este momento."
        items = "; ".join(f"{idx}. {r.prompt}" for idx, r in enumerate(pending, start=1))
        label = "pregunta en búsqueda" if len(pending) == 1 else "preguntas en búsqueda"
        return f"Tienes {len(pending)} {label}: {items}"

    async def _speak_welcome(self) -> None:
        if not self._running or self.voice is None:
            return
        msg = "Hola, ya estoy activo. Estoy listo para comenzar."
        await self._update_display(DisplayMode.SPEAKING, msg[:42])
        try:
            await self.voice.speak_response(msg)
        except Exception as exc:
            logger.debug(f"Saludo de bienvenida omitido: {exc}")
        if self._running:
            await self._update_display(DisplayMode.IDLE, "Listo para conversar")

    async def _on_voice_listening(self, _ev: Event) -> None:
        self._vision_wake_event.set()
        if not self._turn_lock.locked():
            await self._update_display(DisplayMode.LISTENING, "Te escucho...")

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
        if self.voice is not None and getattr(self.voice, "is_muted", lambda: False)():
            return
        if not self._turn_lock.locked():
            await self._update_display(DisplayMode.IDLE, "Listo para conversar")

    async def _preload_fillers(self) -> None:
        """Pre-sintetiza muletillas cortas en RAM (sin escribir disco) para enmascarar latencia."""
        if self.voice is None or not hasattr(self.voice.tts, "synthesize_raw"):
            return
        self._filler_sr = int(getattr(self.voice.tts, "sample_rate", 22050) or 22050)
        phrases = ("A ver...", "Mmm, déjame cachar...", "Un segundo...")
        pcms: List[bytes] = []
        for phrase in phrases:
            try:
                pcm = await self.voice.tts.synthesize_raw(phrase)
                if pcm:
                    pcms.append(pcm)
            except Exception as exc:
                logger.debug(f"No se pudo pre-sintetizar muletilla {phrase!r}: {exc}")
        if pcms:
            self._filler_pcms = pcms
            logger.info(f"Muletillas pre-sintetizadas en RAM: {len(pcms)} frases ({self._filler_sr}Hz)")

    async def _stop_filler(self) -> None:
        task = self._filler_task
        self._filler_task = None
        if task is not None and not task.done():
            task.cancel()
            if self.voice is not None:
                try:
                    await self.voice.tts.cancel()
                except Exception:
                    pass
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _cancel_active_speech(self) -> None:
        self._speech_cancelled = True
        await self._stop_filler()
        self.orchestrator.clear_pending_feedback()
        q = self._active_sentence_q
        if q is not None:
            drained: List[str] = []
            while not q.empty():
                try:
                    item = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if item and item != "¿Está bien esta respuesta?":
                    drained.append(item)
            if drained:
                self._interrupted_remainder.extend(drained)
                self._interrupted_at = time.monotonic()
            await q.put(None)
        if self.voice is not None:
            await self.voice.tts.cancel()

    async def _on_voice_muted(self, ev: Event) -> None:
        duration_s = float(ev.payload.get("duration_s", 15.0))
        await self._cancel_active_speech()
        await self._update_display(DisplayMode.IDLE, f"En silencio ({int(duration_s)}s)...")
        if self._mute_reset_task is not None and not self._mute_reset_task.done():
            self._mute_reset_task.cancel()

        async def _restore_after_mute() -> None:
            try:
                await asyncio.sleep(duration_s)
                if self._running and not self._turn_lock.locked():
                    await self._update_display(DisplayMode.IDLE, "Listo para conversar")
            except asyncio.CancelledError:
                pass

        self._mute_reset_task = asyncio.create_task(_restore_after_mute(), name="akis-mute-reset")

    async def _on_barge_in(self, _ev: Event) -> None:
        await self._cancel_active_speech()
        await self._update_display(DisplayMode.LISTENING, "Te escucho...")

    async def _is_remote_recipient_authorized(self, payload: Dict[str, Any]) -> bool:
        target_person = payload.get("person_id")
        target_sid = payload.get("session_id")
        sess = self.sessions.current_session()
        if not target_person or target_person == "guest":
            return sess is None or sess.person_id in (None, "guest")
        if sess is None or sess.person_id != target_person:
            return False
        if target_sid and getattr(sess, "session_id", None) != target_sid:
            return False
        role = await self.cache.get_user_role(sess.person_id)
        return role is not None

    async def _on_remote_completed(self, ev: Event) -> None:
        text = str(ev.payload.get("text", "")).strip()
        if not text:
            return
        if not await self._is_remote_recipient_authorized(ev.payload):
            logger.warning("Respuesta remota de Odonato descartada: la sesión destinataria cambió o caducó")
            return

        owner = self._session_owner(self.sessions.current_session())

        async def _announce() -> None:
            if not await self._is_remote_recipient_authorized(ev.payload):
                return
            self._speech_cancelled = False
            self._last_response_source = "odonato"
            self._last_feedback_state = ""
            self._last_turn_reply = text
            full_msg = f"Odonato responde que {text}"
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", full_msg) if s.strip()]
            if not sentences:
                sentences = [full_msg]
            for idx, sentence in enumerate(sentences):
                if self._speech_cancelled or not await self._is_remote_recipient_authorized(ev.payload):
                    self._interrupted_remainder = sentences[idx:]
                    self._interrupted_at = time.monotonic()
                    self._interrupted_owner = owner
                    break
                await self._update_display(DisplayMode.SPEAKING, sentence[:42])
                if self.voice is not None:
                    try:
                        await self.voice.speak_response(sentence)
                    except Exception as exc:
                        logger.warning(f"Error hablando respuesta remota: {exc}")
                        break
            if not self._speech_cancelled:
                await self._update_display(DisplayMode.IDLE, "")

        asyncio.create_task(_announce(), name="akis-remote-announce")

    async def _on_remote_failed(self, ev: Event) -> None:
        if not await self._is_remote_recipient_authorized(ev.payload):
            return
        msg = "No pude completar la consulta con Odonato por falta de conexión."
        await self._update_display(DisplayMode.OFFLINE, msg[:42])
        if self.voice is not None:
            try:
                await self.voice.speak_response(msg)
            except Exception:
                pass
        await self._update_display(DisplayMode.IDLE, "")

    async def _refresh_bt_status(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._bt_last_check) < 15.0:
            return
        self._bt_last_check = now
        try:
            proc = await asyncio.create_subprocess_exec(
                "bluetoothctl",
                "info",
                self._bt_mac,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
            txt = stdout.decode("utf-8", errors="ignore")
            self._bt_connected = "Connected: yes" in txt
        except Exception:
            self._bt_connected = False

    async def _refresh_wifi_status(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._wifi_last_check) < 15.0:
            return
        self._wifi_last_check = now
        try:
            proc = await asyncio.create_subprocess_exec(
                "nmcli",
                "-t",
                "-f",
                "ACTIVE,SSID,SIGNAL",
                "dev",
                "wifi",
                "list",
                "--rescan",
                "no",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
            txt = stdout.decode("utf-8", errors="ignore")
            for line in txt.splitlines():
                if line.startswith("yes:"):
                    rest = line[4:]
                    ssid_part, _, sig_part = rest.rpartition(":")
                    self._wifi_connected = True
                    self._wifi_ssid = ssid_part or "Wi-Fi"
                    try:
                        self._wifi_signal = max(0, min(100, int(sig_part.strip())))
                    except ValueError:
                        self._wifi_signal = 0
                    return
            self._wifi_connected = False
            self._wifi_ssid = ""
            self._wifi_signal = 0
        except Exception:
            pass

    async def _update_display(self, mode: DisplayMode, subtitle: str) -> None:
        await self._refresh_bt_status()
        await self._refresh_wifi_status()
        sess = self.sessions.current_session()
        if sess and sess.person_id:
            pending_count = len(
                self.orchestrator.remote_tasks.pending_records(
                    person_id=sess.person_id,
                    session_id=getattr(sess, "session_id", None),
                )
            )
        else:
            pending_count = len(self.orchestrator.remote_tasks.pending_records(person_id="guest"))
        effective_sub = subtitle
        if pending_count > 0 and mode in (DisplayMode.IDLE, DisplayMode.THINKING):
            label = "pregunta en curso sin responder" if pending_count == 1 else "preguntas en curso sin responder"
            effective_sub = f"Odonato: {pending_count} {label}"
        self._last_display_mode = mode
        self._last_display_subtitle = subtitle
        remote_active = self.is_tablet_mode()
        tft_sess = self.tablet_sessions.current_session() if remote_active else sess
        await self.display.render(
            DisplayState(
                mode=mode,
                title="AKIS 2.0",
                subtitle=effective_sub,
                user_label=tft_sess.display_name if tft_sess else None,
                odonato_online=self.sync_svc.is_online,
                pending_queries=pending_count,
                bt_speaker_connected=self._bt_connected,
                bt_speaker_name=self._bt_name,
                wifi_connected=self._wifi_connected,
                wifi_ssid=self._wifi_ssid,
                wifi_signal=self._wifi_signal,
                volume_percent=self._volume_percent,
                shutdown_confirm=(time.monotonic() < self._shutdown_confirm_until),
                response_source=self._last_response_source,
                feedback_state=self._last_feedback_state,
                proactive_enabled=self.proactive.enabled,
                remote_in_use=remote_active,
                gallery_image_path=(
                    self._gallery_files[self._gallery_idx]
                    if (self._gallery_files and 0 <= self._gallery_idx < len(self._gallery_files))
                    else None
                ),
                gallery_index=self._gallery_idx,
                gallery_total=len(self._gallery_files),
            )
        )

    async def _sync_volume_from_system(self) -> None:
        def _read_vol() -> Optional[int]:
            import os
            import re
            import subprocess
            env = dict(os.environ)
            env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
            res = subprocess.run(
                ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
                capture_output=True,
                text=True,
                timeout=2,
                env=env,
            )
            if res.returncode != 0:
                return None
            m = re.search(r"([0-9]+\.[0-9]+)", res.stdout)
            if not m:
                return None
            return max(0, min(100, int(round(float(m.group(1)) * 100))))

        try:
            vol = await asyncio.to_thread(_read_vol)
            if vol is not None:
                self._volume_percent = vol
        except Exception:
            pass

    async def _apply_system_volume(self, percent: int) -> bool:
        def _set_vol() -> bool:
            import os
            import subprocess
            env = dict(os.environ)
            env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
            res = subprocess.run(
                ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{percent / 100.0:.2f}"],
                capture_output=True,
                text=True,
                timeout=2,
                env=env,
            )
            return res.returncode == 0

        try:
            return await asyncio.to_thread(_set_vol)
        except Exception as exc:
            logger.warning(f"No se pudo ajustar volumen: {exc}")
            return False

    async def _execute_poweroff(self) -> None:
        def _run_poweroff() -> None:
            import subprocess
            subprocess.run(["sudo", "-n", "/usr/sbin/poweroff"], check=False, timeout=5)

        try:
            await asyncio.to_thread(_run_poweroff)
        except Exception as exc:
            logger.error(f"Error ejecutando apagado: {exc}")

    async def _on_touch_tap(self, event: Event) -> None:
        self._vision_wake_event.set()
        x = int(event.payload.get("x", -1))
        y = int(event.payload.get("y", -1))
        btn_id = hit_test_touch_button(x, y, mode=self._last_display_mode)
        if btn_id == "vol_down":
            await self._adjust_volume(-10)
        elif btn_id == "vol_up":
            await self._adjust_volume(10)
        elif btn_id == "power":
            await self._handle_power_tap()
        elif btn_id == "thumb_up":
            await self._handle_feedback_tap(1)
        elif btn_id == "thumb_down":
            await self._handle_feedback_tap(-1)
        elif btn_id == "proactive_toggle":
            await self._set_proactive_enabled(not self.proactive.enabled, speak=True)
        elif btn_id == "photos":
            await self._open_gallery()
        elif btn_id == "gallery_prev":
            await self._step_gallery(-1)
        elif btn_id == "gallery_next":
            await self._step_gallery(1)
        elif btn_id == "gallery_delete":
            await self._delete_current_gallery_photo()
        elif btn_id == "gallery_close":
            await self._update_display(DisplayMode.IDLE, "Listo para conversar")

    async def _adjust_volume(self, delta: int) -> None:
        new_vol = max(0, min(100, self._volume_percent + delta))
        self._volume_percent = new_vol
        await self._apply_system_volume(new_vol)
        logger.info(f"Volumen ajustado por touch a {new_vol}%")
        await self._update_display(self._last_display_mode, self._last_display_subtitle)

    async def _set_proactive_enabled(self, enabled: bool, *, speak: bool = True) -> None:
        self.proactive.set_enabled(enabled)
        try:
            await self.cache.set_meta("proactive_enabled", "1" if enabled else "0")
        except Exception as exc:
            logger.warning(f"No se pudo guardar estado proactivo: {exc}")
        msg = "Modo proactivo activado" if enabled else "Modo proactivo desactivado"
        logger.info(msg)
        await self._update_display(self._last_display_mode, msg)
        if speak and self.voice is not None and not self._turn_lock.locked():
            try:
                await self.voice.speak_response(msg)
            except Exception:
                pass
            await self._update_display(self._last_display_mode, "Listo para conversar")

    async def _proactive_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(15.0)
                sess = self.sessions.current_session()
                has_user = sess is not None and bool(sess.person_id) and sess.state != IdentityState.UNKNOWN
                is_muted = bool(self.voice is not None and self.voice.is_muted())
                if not self.proactive.can_initiate(
                    has_recognized_user=has_user,
                    is_busy=self._turn_lock.locked(),
                    is_muted=is_muted,
                ):
                    continue
                if self.proactive.awaiting_proactive_reply:
                    self.proactive.record_ignored_or_declined()
                async with self._turn_lock:
                    sess = self.sessions.current_session()
                    if sess is None or not sess.person_id:
                        continue
                    recent_topics: list[str] = []
                    try:
                        mems = await self.cache.search_memories(sess.person_id, limit=3)
                        for m in mems:
                            meta = m.get("metadata") or {}
                            tp = str(meta.get("topic") or "").strip()
                            if tp:
                                recent_topics.append(tp)
                    except Exception:
                        pass
                    msg = ""
                    if self.orchestrator.is_odonato_online_fn() and recent_topics:
                        remote_ai = getattr(self.orchestrator.remote_tasks, "remote_ai", None)
                        if remote_ai is not None:
                            try:
                                from src.interfaces.ai import AIRequest
                                req = AIRequest(
                                    prompt=(
                                        f"El usuario {sess.display_name} recientemente preguntó o habló sobre: '{recent_topics[0]}'. "
                                        "Genera UNA sola pregunta breve, cálida y curiosa (máximo 20 palabras) para iniciar charla sobre por qué le interesó ese tema o profundizar en él."
                                    ),
                                    system_prompt="Eres un robot acompañante curioso y empático. Responde solo con la pregunta, sin comillas.",
                                    person_id=sess.person_id,
                                )
                                resp = await asyncio.wait_for(remote_ai.generate(req), timeout=8.0)
                                msg = (resp.text or "").strip().strip('"')
                            except Exception:
                                msg = ""
                    if not msg:
                        msg = self.proactive.next_local_opener(sess.display_name, recent_topics=recent_topics)
                    self.proactive.mark_initiated()
                    rec_fn = getattr(self.orchestrator, "record_proactive_message", None)
                    if callable(rec_fn):
                        rec_fn(sess, msg)
                    logger.info(f"Iniciativa proactiva para {sess.display_name}: {msg}")
                    await self._update_display(DisplayMode.SPEAKING, msg[:42])
                    if self.voice is not None:
                        try:
                            await self.voice.speak_response(msg)
                        except Exception as exc:
                            logger.warning(f"Error en habla proactiva: {exc}")
                    await self._update_display(DisplayMode.IDLE, msg[:42])
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(f"Ciclo proactivo: {exc}")

    async def _handle_feedback_tap(self, reward: int) -> None:
        if not self._last_turn_reply:
            await self._update_display(self._last_display_mode, "Sin respuesta para evaluar")
            return
        src = self._last_response_source or "local"
        try:
            await self.cache.save_response_feedback(
                user_id=self._last_turn_user_id,
                query_text=self._last_turn_query or "consulta",
                response_text=self._last_turn_reply,
                source=src,
                reward=reward,
                image_path=self._last_turn_image_path,
            )
        except Exception as exc:
            logger.warning(f"No se pudo guardar feedback RL: {exc}")
        self._last_feedback_state = "up" if reward > 0 else "down"
        logger.info(f"Feedback RL guardado: reward={reward:+d} source={src} query={self._last_turn_query[:40]!r}")
        if reward > 0:
            await self._update_display(self._last_display_mode, "¡Gracias! Aprendí que estuvo bien.")
            return
        if src == "local" and self.orchestrator.is_odonato_online_fn() and self._last_turn_query:
            await self._update_display(DisplayMode.THINKING, "Mejorando con Odonato...")
            remote_ai = getattr(self.orchestrator.remote_tasks, "remote_ai", None)
            if remote_ai is not None:
                try:
                    from src.interfaces.ai import AIRequest
                    req = AIRequest(
                        prompt=self._last_turn_query,
                        system_prompt="El usuario rechazó la respuesta anterior por imprecisa. Da una respuesta clara, breve y correcta en español.",
                        person_id=self._last_turn_user_id,
                    )
                    resp = await asyncio.wait_for(remote_ai.generate(req), timeout=15.0)
                    better = (resp.text or "").strip()
                    if better:
                        self._last_response_source = "odonato"
                        self._last_feedback_state = ""
                        self._last_turn_reply = better
                        await self._speak_sentences(better)
                        await self._update_display(DisplayMode.IDLE, "")
                        return
                except Exception as exc:
                    logger.warning(f"Error mejorando respuesta con Odonato: {exc}")
        if self._last_turn_image_path:
            await self._update_display(self._last_display_mode, "Anotado sobre esa foto. Revisa encuadre.")
        else:
            await self._update_display(self._last_display_mode, "Anotado, mejoraré esa respuesta.")

    async def _capture_and_save_vision_frame(self) -> Optional[tuple[str, str]]:
        use_tablet = (
            self.is_tablet_mode()
            and self._tablet_last_jpeg is not None
            and (time.monotonic() - self._tablet_last_jpeg_ts) <= 15.0
        )
        if use_tablet:
            tablet_jpeg = self._tablet_last_jpeg

            def _save_tablet_jpeg() -> tuple[str, str]:
                import base64
                import os
                from datetime import datetime

                self._vision_dir.mkdir(parents=True, exist_ok=True)
                fname = f"cap_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:19]}.jpg"
                out_path = self._vision_dir / fname
                out_path.write_bytes(tablet_jpeg)
                try:
                    os.chmod(out_path, 0o600)
                except OSError:
                    pass
                existing = sorted(self._vision_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
                for old in existing[15:]:
                    try:
                        old.unlink()
                    except OSError:
                        pass
                return str(out_path), base64.b64encode(tablet_jpeg).decode("ascii")

            try:
                return await asyncio.to_thread(_save_tablet_jpeg)
            except Exception as exc:
                logger.warning(f"Error guardando captura visual tablet: {exc}")
                return None

        if not self.camera:
            return None
        frame = await self.camera.get_latest_frame()
        if frame is None or not frame.data:
            return None

        def _save_jpeg() -> tuple[str, str]:
            import base64
            import io
            import os
            from datetime import datetime
            from PIL import Image

            self._vision_dir.mkdir(parents=True, exist_ok=True)
            img = Image.frombytes("RGB", (frame.width, frame.height), frame.data)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            jpeg_bytes = buf.getvalue()
            fname = f"cap_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:19]}.jpg"
            out_path = self._vision_dir / fname
            out_path.write_bytes(jpeg_bytes)
            try:
                os.chmod(out_path, 0o600)
            except OSError:
                pass
            existing = sorted(self._vision_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in existing[15:]:
                try:
                    old.unlink()
                except OSError:
                    pass
            return str(out_path), base64.b64encode(jpeg_bytes).decode("ascii")

        try:
            return await asyncio.to_thread(_save_jpeg)
        except Exception as exc:
            logger.warning(f"Error guardando captura visual: {exc}")
            return None

    async def _open_gallery(self) -> None:
        if self._vision_dir.exists():
            files = sorted(self._vision_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
            self._gallery_files = [str(p) for p in files]
        else:
            self._gallery_files = []
        self._gallery_idx = 0
        await self._update_display(DisplayMode.GALLERY, "")

    async def _step_gallery(self, delta: int) -> None:
        if not self._gallery_files:
            await self._update_display(DisplayMode.GALLERY, "")
            return
        self._gallery_idx = (self._gallery_idx + delta) % len(self._gallery_files)
        await self._update_display(DisplayMode.GALLERY, "")

    async def _delete_current_gallery_photo(self) -> None:
        if self._gallery_files and 0 <= self._gallery_idx < len(self._gallery_files):
            target = Path(self._gallery_files.pop(self._gallery_idx))
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            if self._gallery_idx >= len(self._gallery_files):
                self._gallery_idx = max(0, len(self._gallery_files) - 1)
        await self._update_display(DisplayMode.GALLERY, "")

    async def _handle_power_tap(self) -> None:
        now = time.monotonic()
        if now >= self._shutdown_confirm_until:
            self._shutdown_confirm_until = now + 5.0
            if self._shutdown_reset_task is not None:
                self._shutdown_reset_task.cancel()

            async def _reset_confirm() -> None:
                await asyncio.sleep(5.1)
                if self._running and time.monotonic() >= self._shutdown_confirm_until:
                    self._shutdown_confirm_until = 0.0
                    await self._update_display(self._last_display_mode, "Listo para conversar")

            self._shutdown_reset_task = asyncio.create_task(_reset_confirm(), name="akis-shutdown-confirm-reset")
            await self._update_display(self._last_display_mode, "Toca de nuevo para apagar")
            return

        self._shutdown_confirm_until = 0.0
        if self._shutdown_reset_task is not None:
            self._shutdown_reset_task.cancel()
            self._shutdown_reset_task = None
        logger.warning("Apagado solicitado por botón táctil")
        await self._update_display(DisplayMode.ALERT, "Apagando el sistema...")
        await self._execute_poweroff()

    def _is_vision_paused(self) -> bool:
        return (
            self.is_tablet_mode()
            or self._turn_lock.locked()
            or self._last_display_mode in (DisplayMode.THINKING, DisplayMode.SPEAKING)
        )

    async def _run_vision_cycle_once(self) -> None:
        if not self.camera or not self.detector or not self.detector.is_ready:
            return
        async with self._vision_lock:
            frame = await self.camera.get_latest_frame()
            if frame is None or not frame.npu_data:
                return

            dets = await asyncio.to_thread(self.detector.detect, frame.npu_data, frame.width, frame.height)
            if not dets or dets[0].confidence < 0.75:
                if self.sessions.current_session() is not None:
                    self._vision_no_face_streak += 1
                    if self._vision_no_face_streak >= 3:
                        self._vision_no_face_streak = 0
                        self._vision_unknown_streak = 0
                        self.sessions.clear()
                        logger.info("Sesión anterior cerrada: sin rostro frente a la cámara")
                        await self._update_display(DisplayMode.IDLE, "Listo para conversar")
                return

            self._vision_no_face_streak = 0
            det = dets[0]
            q = self.quality.assess(frame.data, frame.width, frame.height, det.bbox)
            if not q.passed:
                return
            live_ok = self.liveness.evaluate_sync(frame.data, frame.width, frame.height, det)
            if not live_ok or not self.face_extractor or not self.face_extractor.is_ready:
                return

            emb = await self.face_extractor.extract(frame.data, frame.width, frame.height)
            if emb is None:
                logger.info(f"Visión: rostro conf={det.confidence} bbox={det.bbox} pero face_api no extrajo descriptor")
                return

            gallery = await self.cache.load_active_gallery()
            # Nota: identify() (1:N) produce KNOWN para saludo/personalización básica;
            # acciones privadas exigen AUTHENTICATED (verificación 1:1 vía matcher.verify()).
            decision = self.matcher.identify(emb, gallery, quality_ok=True, liveness_verified=True)
            prev_sess = self.sessions.current_session()
            if decision.state == IdentityState.KNOWN:
                self._vision_unknown_streak = 0
                if prev_sess is not None and prev_sess.person_id == decision.person_id:
                    self.sessions.refresh_current()
                    return
                sess = await self.sessions.apply_decision(decision)
                if sess:
                    logger.info(f"Usuario reconocido: {sess.display_name} (score={decision.score})")
                    await self._update_display(DisplayMode.IDLE, f"Hola {sess.display_name}")
            else:
                logger.info(f"Visión: sin coincidencia ({decision.state.value}, score={decision.score})")
                if prev_sess is not None:
                    self._vision_unknown_streak += 1
                    if self._vision_unknown_streak >= 2:
                        self._vision_unknown_streak = 0
                        self.sessions.clear()
                        logger.info("Sesión anterior cerrada: rostro desconocido frente a la cámara")
                        await self._update_display(DisplayMode.IDLE, "Listo para conversar")

    async def _vision_loop(self) -> None:
        while self._running:
            try:
                has_sess = self.sessions.current_session() is not None
                timeout_s = 15.0 if has_sess else max(15.0, self.vision_interval_s)
                try:
                    await asyncio.wait_for(self._vision_wake_event.wait(), timeout=timeout_s)
                except asyncio.TimeoutError:
                    pass
                self._vision_wake_event.clear()
                if self._is_vision_paused():
                    continue
                await self._run_vision_cycle_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(f"Ciclo visión: {exc}")

    async def process_due_reminders_once(self) -> int:
        """Evalúa recordatorios vencidos (incluso sin sesión activa) y marca entrega solo si se emitió."""
        due = await self.reminders.list_due_reminders(user_id=None)
        delivered = 0
        for item in due:
            sess = self.sessions.current_session()
            is_owner_recognized = (
                sess is not None
                and sess.person_id == item.user_id
                and sess.state in (IdentityState.KNOWN, IdentityState.AUTHENTICATED)
                and (await self.cache.get_user_role(sess.person_id)) is not None
            )
            if is_owner_recognized:
                msg = f"Recordatorio: {item.title}"
                if item.dosage_note:
                    msg = f"{msg}. {item.dosage_note}"
            else:
                msg = "Tienes un recordatorio programado."

            try:
                await self._update_display(DisplayMode.ALERT, msg[:42])
                if self.voice is not None:
                    await self.voice.speak_response(msg)
                await self.reminders.mark_delivered(item.reminder_id)
                delivered += 1
            except Exception as exc:
                attempts = await self.reminders.mark_delivery_failed(item.reminder_id, str(exc))
                logger.warning(f"Fallo emitiendo recordatorio {item.reminder_id} (intento {attempts}): {exc}")
        return delivered

    async def _reminder_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(30.0)
                await self.process_due_reminders_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(f"Ciclo recordatorios: {exc}")

    def kiosk_state(self) -> Dict[str, Any]:
        """Devuelve el estado completo para la interfaz kiosko/tablet en paralelo a la TFT."""
        mode_labels = {
            DisplayMode.IDLE: "EN ESPERA",
            DisplayMode.LISTENING: "ESCUCHANDO...",
            DisplayMode.THINKING: "PENSANDO...",
            DisplayMode.SPEAKING: "HABLANDO",
            DisplayMode.ALERT: "ANALIZANDO...",
            DisplayMode.GALLERY: "GALERÍA",
            DisplayMode.OFFLINE: "SIN CONEXIÓN",
        }
        t_mode = self.is_tablet_mode()
        t_sess = self.tablet_sessions.current_session() if t_mode else None
        if t_mode:
            user_label = f"Hola, {t_sess.display_name}" if (t_sess and t_sess.display_name) else "Hola"
        else:
            user_label = "Modo Radxa (Cámara Tablet apagada)"
        return {
            "mode": mode_labels.get(self._last_display_mode, str(self._last_display_mode.value).upper()),
            "subtitle": self._last_display_subtitle,
            "user_label": user_label,
            "bt_speaker_connected": self._bt_connected,
            "bt_speaker_name": self._bt_name,
            "wifi_connected": self._wifi_connected,
            "wifi_ssid": self._wifi_ssid,
            "wifi_signal": self._wifi_signal,
            "volume_percent": self._volume_percent,
            "response_source": self._last_response_source,
            "feedback_state": self._last_feedback_state,
            "last_query": self._last_turn_query,
            "last_reply": self._last_turn_reply,
            "proactive_enabled": self.proactive.enabled,
            "odonato_direct_enabled": bool(getattr(self.orchestrator, "prefer_remote_when_online", False)),
            "odonato_online": self.sync_svc.is_online,
            "tablet_mode": t_mode,
        }

    def is_tablet_mode(self) -> bool:
        """Indica si los periféricos activos son los de la tablet (con auto-retorno tras 20s sin señal)."""
        if self._tablet_mode and (time.monotonic() - self._tablet_last_seen) > 20.0:
            self._tablet_mode = False
            self.tablet_sessions.clear()
            if self.voice is not None and hasattr(self.voice, "remote_peripherals_active"):
                self.voice.remote_peripherals_active = False
            logger.info("Modo periféricos Tablet expirado por inactividad; volviendo a Radxa")
        return self._tablet_mode

    async def set_tablet_mode(self, enabled: bool) -> None:
        self._tablet_mode = bool(enabled)
        self.tablet_sessions.clear()
        self._tablet_no_face_streak = 0
        if self._tablet_mode:
            self._tablet_last_seen = time.monotonic()
        if self.voice is not None and hasattr(self.voice, "remote_peripherals_active"):
            self.voice.remote_peripherals_active = self._tablet_mode
        msg = "Periféricos: Tablet activa" if self._tablet_mode else "Periféricos: Radxa activa"
        logger.info(msg)
        await self._update_display(self._last_display_mode, msg)

    async def synthesize_wav_b64(self, text: str) -> str:
        """Sintetiza texto con Piper y devuelve audio WAV codificado en base64 para reproducir en tablet."""
        import base64
        import io
        import wave

        if not text or self.voice is None or not hasattr(self.voice, "tts"):
            return ""
        tts = self.voice.tts
        synth_fn = getattr(tts, "synthesize_raw", None)
        if not callable(synth_fn):
            return ""
        pcm = await synth_fn(text)
        if not pcm:
            return ""
        sr = int(getattr(tts, "sample_rate", 22050) or 22050)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    async def process_tablet_frame(self, jpeg_bytes: bytes, *, recognize: bool = True) -> Dict[str, Any]:
        """Procesa un fotograma JPEG enviado desde la cámara de la tablet usando el pipeline biométrico."""
        import io
        from PIL import Image, ImageOps

        self._tablet_last_seen = time.monotonic()
        self._tablet_last_jpeg = jpeg_bytes
        self._tablet_last_jpeg_ts = time.monotonic()
        if not self._tablet_mode:
            await self.set_tablet_mode(True)

        if not recognize:
            sess = self.tablet_sessions.current_session()
            return {
                "ok": True,
                "recognized": bool(sess and sess.display_name),
                "cam_status": "rear",
                "user_label": f"Hola, {sess.display_name}" if (sess and sess.display_name) else "Hola",
            }

        if self._turn_lock.locked() or not self.detector or not self.detector.is_ready:
            logger.info(
                f"Visión tablet omitida (turn_locked={self._turn_lock.locked()}, "
                f"detector_ready={bool(self.detector and self.detector.is_ready)})"
            )
            sess = self.tablet_sessions.current_session()
            return {
                "ok": True,
                "user_label": f"Hola, {sess.display_name}" if (sess and sess.display_name) else "Hola",
            }

        def _decode_rgb() -> tuple[bytes, bytes, int, int]:
            img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
            img_640 = ImageOps.pad(img, (640, 480), color=(0, 0, 0))
            img_320 = img_640.resize((320, 320), Image.Resampling.BILINEAR)
            return img_640.tobytes(), img_320.tobytes(), 640, 480

        try:
            rgb_bytes, npu_bytes, width, height = await asyncio.to_thread(_decode_rgb)
        except Exception as exc:
            raise ValueError(f"Imagen JPEG inválida: {exc}")

        dets = await asyncio.to_thread(self.detector.detect, npu_bytes, width, height)
        if not dets or dets[0].confidence < 0.70:
            logger.info(f"Visión tablet: sin rostro válido (dets={len(dets)}, conf={dets[0].confidence if dets else 0:.2f})")
            if self.tablet_sessions.current_session() is not None:
                self._tablet_no_face_streak += 1
                if self._tablet_no_face_streak >= 5:
                    self._tablet_no_face_streak = 0
                    self.tablet_sessions.clear()
                    await self._update_display(DisplayMode.IDLE, "Listo para conversar")
            sess = self.tablet_sessions.current_session()
            return {
                "ok": True,
                "recognized": False,
                "cam_status": "no_face",
                "user_label": f"Hola, {sess.display_name}" if (sess and sess.display_name) else "Hola",
            }

        self._tablet_no_face_streak = 0
        det = dets[0]
        q = self.quality.assess(rgb_bytes, width, height, det.bbox)
        cam_status = "unknown"
        if not q.passed:
            logger.info(f"Visión tablet: calidad insuficiente ({q})")
            cam_status = "too_dark" if "too_dark" in getattr(q, "reasons", ()) else "low_quality"
        elif not self.liveness.evaluate_sync(rgb_bytes, width, height, det):
            logger.info("Visión tablet: liveness no superado")
        elif self.face_extractor and self.face_extractor.is_ready:
            emb = await self.face_extractor.extract(rgb_bytes, width, height)
            if emb is None:
                logger.info(f"Visión tablet: rostro conf={det.confidence:.2f} pero face_api no extrajo descriptor")
            else:
                gallery = await self.cache.load_active_gallery()
                decision = self.matcher.identify(emb, gallery, quality_ok=True, liveness_verified=True)
                prev_sess = self.tablet_sessions.current_session()
                if decision.state == IdentityState.KNOWN:
                    cam_status = "recognized"
                    if prev_sess is None or prev_sess.person_id != decision.person_id:
                        sess = await self.tablet_sessions.apply_decision(decision)
                        if sess:
                            logger.info(f"Usuario reconocido (cámara tablet): {sess.display_name} (score={decision.score})")
                            await self._update_display(DisplayMode.IDLE, f"Hola {sess.display_name}")
                    else:
                        self.tablet_sessions.refresh_current()
                else:
                    logger.info(f"Visión tablet: sin coincidencia ({decision.state.value}, score={decision.score})")

        sess = self.tablet_sessions.current_session()
        if sess and sess.display_name:
            cam_status = "recognized"
        return {
            "ok": True,
            "recognized": bool(sess and sess.display_name),
            "cam_status": cam_status,
            "user_label": f"Hola, {sess.display_name}" if (sess and sess.display_name) else "Hola",
        }

    async def process_tablet_audio(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
        *,
        require_wake: bool = False,
    ) -> Dict[str, Any]:
        """Transcribe audio PCM16 enviado desde el micrófono de la tablet y devuelve respuesta + WAV."""
        self._tablet_last_seen = time.monotonic()
        if not self._tablet_mode:
            await self.set_tablet_mode(True)
        if self.voice is None or not hasattr(self.voice, "stt"):
            raise RuntimeError("STT no disponible")
        if not pcm16_bytes or len(pcm16_bytes) < 6400:
            return {"ok": True, "heard": "", "reply": "", "audio_wav_b64": ""}

        from src.audio.vad import EnergyVAD
        from src.speech.pipeline import _HALLUCINATION_RE

        rms = EnergyVAD.compute_rms(pcm16_bytes)
        if rms < 250.0:
            return {"ok": True, "heard": "", "reply": "", "audio_wav_b64": ""}

        vad = getattr(self.voice, "vad", None)
        gate_fn = getattr(vad, "has_speech_content", None)
        if callable(gate_fn) and not gate_fn(pcm16_bytes, sample_rate, min_voiced_s=0.18):
            logger.info(f"Audio tablet descartado por SileroVAD (rms={rms:.1f}, bytes={len(pcm16_bytes)})")
            return {"ok": True, "heard": "", "reply": "", "audio_wav_b64": ""}

        text = await self.voice.stt.transcribe(pcm16_bytes, sample_rate, "es")
        text = (text or "").strip()
        if not text or _HALLUCINATION_RE.match(text):
            return {"ok": True, "heard": "", "reply": "", "audio_wav_b64": ""}
        if require_wake and hasattr(self.voice, "_matches_wake_word") and not self.voice._matches_wake_word(text):
            logger.info(f"Audio tablet ignorado (sin wake word): {text!r}")
            return {"ok": True, "heard": "", "reply": "", "audio_wav_b64": ""}
        logger.info(f"Audio tablet transcrito ({len(pcm16_bytes)}B, rms={rms:.0f}): {text!r}")

        import re
        heard_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", text.lower()).strip()
        if (
            self._tablet_last_reply_norm
            and (time.monotonic() - self._tablet_last_reply_ts) <= 12.0
            and len(heard_norm) >= 6
            and heard_norm in self._tablet_last_reply_norm
        ):
            logger.info(f"Audio tablet descartado por eco propio: {text!r}")
            return {"ok": True, "heard": "", "reply": "", "audio_wav_b64": ""}

        t_sess = self.tablet_sessions.refresh_current()
        result = await self.handle_user_text(
            text,
            speak=False,
            use_live_camera_session=False,
            session_override=t_sess,
        )
        reply = (result.get("reply") or "").strip()
        tid = result.get("remote_task_id")
        if tid and hasattr(self.orchestrator, "remote_tasks"):
            record = await self.orchestrator.remote_tasks.wait_result(tid)
            if record and record.state.value == "completed":
                reply = (record.response_text or "").strip()
                result["source"] = "odonato"
            else:
                reply = "No pude completar la consulta remota."
                result["source"] = "local"

        if reply:
            self._tablet_last_reply_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", reply.lower()).strip()
            self._tablet_last_reply_ts = time.monotonic()
        wav_b64 = await self.synthesize_wav_b64(reply) if reply else ""
        return {
            "ok": True,
            "heard": text,
            "reply": reply,
            "source": result.get("source", "local"),
            "audio_wav_b64": wav_b64,
        }

    async def process_tablet_audio_stream(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
        *,
        require_wake: bool = False,
    ):
        """Transcribe audio de la tablet y devuelve NDJSON por frase (streaming de TTS)."""
        self._tablet_last_seen = time.monotonic()
        if not self._tablet_mode:
            await self.set_tablet_mode(True)
        if self.voice is None or not hasattr(self.voice, "stt"):
            raise RuntimeError("STT no disponible")
        if not pcm16_bytes or len(pcm16_bytes) < 6400:
            yield {"type": "done", "heard": "", "reply": "", "source": "local"}
            return

        from src.audio.vad import EnergyVAD
        from src.speech.pipeline import _HALLUCINATION_RE

        rms = EnergyVAD.compute_rms(pcm16_bytes)
        if rms < 250.0:
            yield {"type": "done", "heard": "", "reply": "", "source": "local"}
            return

        vad = getattr(self.voice, "vad", None)
        gate_fn = getattr(vad, "has_speech_content", None)
        if callable(gate_fn) and not gate_fn(pcm16_bytes, sample_rate, min_voiced_s=0.18):
            yield {"type": "done", "heard": "", "reply": "", "source": "local"}
            return

        text = await self.voice.stt.transcribe(pcm16_bytes, sample_rate, "es")
        text = (text or "").strip()
        if not text or _HALLUCINATION_RE.match(text):
            yield {"type": "done", "heard": "", "reply": "", "source": "local"}
            return
        if require_wake and hasattr(self.voice, "_matches_wake_word") and not self.voice._matches_wake_word(text):
            yield {"type": "done", "heard": "", "reply": "", "source": "local"}
            return

        import re
        heard_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", text.lower()).strip()
        if (
            self._tablet_last_reply_norm
            and (time.monotonic() - self._tablet_last_reply_ts) <= 12.0
            and len(heard_norm) >= 6
            and heard_norm in self._tablet_last_reply_norm
        ):
            logger.info(f"Audio tablet descartado por eco propio: {text!r}")
            yield {"type": "done", "heard": "", "reply": "", "source": "local"}
            return

        logger.info(f"Audio tablet stream ({len(pcm16_bytes)}B, rms={rms:.0f}): {text!r}")
        yield {"type": "heard", "heard": text}

        t_sess = self.tablet_sessions.refresh_current()
        clean_q = _LEADING_WAKE_RE.sub("", text).strip() or text
        if _VISION_QUERY_RE.search(clean_q):
            res = await self.handle_user_text(
                text,
                speak=False,
                use_live_camera_session=False,
                session_override=t_sess,
            )
            reply = (res.get("reply") or "").strip()
            src = res.get("source", "local")
            if reply:
                self._tablet_last_reply_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", reply.lower()).strip()
                self._tablet_last_reply_ts = time.monotonic()
                wav_b64 = await self.synthesize_wav_b64(reply)
                yield {"type": "sentence", "text": reply, "audio_wav_b64": wav_b64, "source": src}
            yield {"type": "done", "heard": text, "reply": reply, "source": src}
            return

        sent_q: asyncio.Queue[Optional[str]] = asyncio.Queue()
        streamed_any = False

        async def _on_sentence(s: str) -> None:
            nonlocal streamed_any
            if s.strip():
                streamed_any = True
                await sent_q.put(s.strip())

        async def _run_turn():
            try:
                return await self.orchestrator.handle_user_turn(text, t_sess, on_sentence=_on_sentence)
            finally:
                await sent_q.put(None)

        async with self._turn_lock:
            self._last_turn_query = clean_q
            self._last_turn_user_id = t_sess.person_id if t_sess else None
            turn_task = asyncio.create_task(_run_turn())
            parts: List[str] = []
            while True:
                item = await sent_q.get()
                if item is None:
                    break
                parts.append(item)
                wav_b64 = await self.synthesize_wav_b64(item)
                yield {"type": "sentence", "text": item, "audio_wav_b64": wav_b64, "source": "odonato"}
            turn_res = await turn_task
            reply = (turn_res.immediate_text or "").strip()
            src = turn_res.source
            if not streamed_any and reply:
                wav_b64 = await self.synthesize_wav_b64(reply)
                yield {"type": "sentence", "text": reply, "audio_wav_b64": wav_b64, "source": src}
            self._last_turn_reply = reply
            self._last_response_source = src
            if reply:
                self._tablet_last_reply_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", reply.lower()).strip()
                self._tablet_last_reply_ts = time.monotonic()
            await self._update_display(DisplayMode.IDLE, "")
            yield {"type": "done", "heard": text, "reply": reply, "source": src}

    async def enroll_user_from_tablet(self, display_name: str, images_b64: List[str]) -> Dict[str, Any]:
        """Enrola un usuario nuevo localmente usando fotogramas capturados desde la tablet."""
        import base64
        import io
        from datetime import datetime, timezone
        from uuid import uuid4
        import numpy as np
        from PIL import Image, ImageOps

        clean_name = " ".join((display_name or "").strip().split())
        if len(clean_name) < 2 or len(clean_name) > 40:
            raise ValueError("El nombre debe tener entre 2 y 40 caracteres")
        if not images_b64 or len(images_b64) > 5:
            raise ValueError("Debes enviar entre 1 y 5 fotos")
        if not self.detector or not self.detector.is_ready or not self.face_extractor or not self.face_extractor.is_ready:
            raise RuntimeError("Detector o extractor facial no disponible")

        embeddings: List[List[float]] = []
        for idx, b64 in enumerate(images_b64):
            raw_b64 = b64.split(",", 1)[-1]
            try:
                jpeg_bytes = base64.b64decode(raw_b64)
            except Exception as exc:
                raise ValueError(f"Foto {idx + 1} inválida: {exc}")

            def _prep() -> tuple[bytes, bytes]:
                img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
                img_640 = ImageOps.pad(img, (640, 480), color=(0, 0, 0))
                img_320 = img_640.resize((320, 320), Image.Resampling.BILINEAR)
                return img_640.tobytes(), img_320.tobytes()

            rgb_bytes, npu_bytes = await asyncio.to_thread(_prep)
            dets = await asyncio.to_thread(self.detector.detect, npu_bytes, 640, 480)
            if not dets or dets[0].confidence < 0.70:
                continue
            q = self.quality.assess(rgb_bytes, 640, 480, dets[0].bbox)
            if not q.passed:
                continue
            emb = await self.face_extractor.extract(rgb_bytes, 640, 480)
            if emb is not None:
                embeddings.append(list(emb))

        if not embeddings:
            raise ValueError("No se pudo extraer un rostro claro. Mejora la luz y mira de frente.")

        mean_arr = np.mean(np.array(embeddings, dtype=np.float32), axis=0)
        norm = float(np.linalg.norm(mean_arr))
        if norm > 0:
            mean_arr = mean_arr / norm
        mean_emb = [float(x) for x in mean_arr.tolist()]

        user_id = f"local-{uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        await self.cache.upsert_users(
            [
                {
                    "id": user_id,
                    "display_name": clean_name,
                    "role": "user",
                    "is_active": True,
                    "face_embedding": mean_emb,
                    "updated_at": now_iso,
                }
            ]
        )
        enc_rows = [
            {
                "id": f"enc-{uuid4().hex[:12]}",
                "user_id": user_id,
                "face_encoding": emb,
                "quality_score": 1.0,
                "source": "tablet_enroll",
                "created_at": now_iso,
            }
            for emb in embeddings
        ]
        await self.cache.upsert_face_encodings(enc_rows)
        logger.info(f"Usuario enrolado desde tablet: {clean_name} ({user_id}, {len(embeddings)} muestras)")
        return {
            "ok": True,
            "user_id": user_id,
            "display_name": clean_name,
            "samples_saved": len(embeddings),
        }

    async def handle_kiosk_action(self, action: str, value: Any = None) -> Dict[str, Any]:
        """Ejecuta una acción de control enviada desde el panel kiosko de la tablet."""
        act = (action or "").strip().lower()
        if act == "volume_delta":
            delta = int(value) if value is not None else 0
            await self._adjust_volume(delta)
        elif act == "set_proactive":
            await self._set_proactive_enabled(bool(value), speak=not self.is_tablet_mode())
        elif act == "set_tablet_mode":
            await self.set_tablet_mode(bool(value))
        elif act == "tablet_heartbeat":
            if self._tablet_mode:
                self._tablet_last_seen = time.monotonic()
        elif act == "set_odonato_direct":
            enabled = bool(value)
            if hasattr(self.orchestrator, "prefer_remote_when_online"):
                self.orchestrator.prefer_remote_when_online = enabled
            await self._update_display(
                self._last_display_mode,
                f"Odonato directo {'activado' if enabled else 'desactivado'}",
            )
        elif act == "feedback":
            reward = 1 if int(value or 0) >= 0 else -1
            await self._handle_feedback_tap(reward)
        elif act == "stop_tts":
            if self.voice is not None and hasattr(self.voice, "tts") and hasattr(self.voice.tts, "cancel"):
                await self.voice.tts.cancel()
            await self._update_display(DisplayMode.IDLE, "Voz detenida")
        elif act == "shutdown":
            if bool(value):
                logger.warning("Apagado solicitado desde panel kiosko")
                await self._update_display(DisplayMode.ALERT, "Apagando el sistema...")
                await self._execute_poweroff()
        else:
            raise ValueError(f"Acción kiosko desconocida: {action}")
        return {"ok": True, "action": act, "kiosk": self.kiosk_state()}

    def list_vision_photos(self) -> list[str]:
        """Lista los nombres de archivo de las capturas visuales ordenadas de más reciente a más antigua."""
        if not self._vision_dir.exists():
            return []
        files = sorted(self._vision_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [p.name for p in files]

    def get_vision_photo_path(self, filename: str) -> Optional[Path]:
        """Valida el nombre de archivo (sin path traversal) y devuelve su ruta si existe."""
        if not filename or Path(filename).name != filename or not filename.endswith(".jpg"):
            return None
        candidate = (self._vision_dir / filename).resolve()
        try:
            base = self._vision_dir.resolve()
            if candidate.parent != base or not candidate.is_file():
                return None
        except OSError:
            return None
        return candidate
