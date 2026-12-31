"""Punto de entrada de AKIS 2.0 (modo smoke para pruebas y modo daemon interactivo)."""

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
import signal
from typing import Optional

import uvicorn

from config.settings import AkisSettings, get_settings
from src.ai_local import LocalAIService, LocalOllamaClient, RkllmLocalClient
from src.audio import AlsaAudioCapture, EnergyVAD, SileroVAD, VoiceTurnManager
from src.biometrics import BiometricMatcher, FaceApiExtractor, PassiveLivenessEvaluator
from src.biometrics.session import ActiveSession, IdentitySessionManager
from src.interfaces.biometrics import IdentityState
from src.camera import GStreamerCameraService
from src.cognitive import (
    CognitiveContextBridge,
    ConversationOrchestrator,
    OdonatoCognitiveClient,
    QueryRouter,
    RemoteOdonatoLLMClient,
    RemoteTaskManager,
)
from src.core import (
    BoundedEventBus,
    Event,
    Event,
    ComponentHealth,
    HealthRegistry,
    HealthState,
    ServiceSupervisor,
    configure_logging,
    get_logger,
)
from src.core.http_api import create_akis_http_app
from src.coordinator import AkisInteractiveCoordinator
from src.cognitive.conversation_memory import ShortTermMemory
from src.display import DisplayService, ILI9488SpiBackend, NullDisplayBackend, NullTouchBackend, TouchPoint, TouchService, XPT2046SpiBackend, NullTouchBackend, TouchPoint, TouchService, XPT2046SpiBackend
from src.interfaces import NullRoboticsController
from src.memory import AkisCacheDB, LocalOutboxQueue
from src.odonato_client import BiometricSyncService, OdonatoBiometricClient
from src.routines import ReminderService, RoutineManager
from src.speech import HybridWhisperRknnSTT, PiperTTS, VoicePipelineService, WhisperCliSTT
from src.vision import FaceQualityAssessor, RetinaFaceRKNNDetector


@dataclass
class AkisRuntime:
    settings: AkisSettings
    bus: BoundedEventBus
    health: HealthRegistry
    supervisor: ServiceSupervisor
    robotics: NullRoboticsController


def build_runtime(settings: AkisSettings | None = None) -> AkisRuntime:
    """Construye la infraestructura base de AKIS 2.0 sin acoplar hardware físico."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.akis_log_level, json_format=cfg.akis_log_json)
    logger = get_logger("main")

    bus = BoundedEventBus(
        maxsize=cfg.akis_event_queue_maxsize,
        handler_timeout_s=cfg.akis_default_task_timeout_s,
    )
    health = HealthRegistry()
    supervisor = ServiceSupervisor(
        startup_timeout_s=cfg.akis_default_task_timeout_s,
        shutdown_timeout_s=cfg.akis_shutdown_timeout_s,
    )
    robotics = NullRoboticsController()

    health.register(
        "event_bus",
        lambda: ComponentHealth(
            name="event_bus",
            state=HealthState.HEALTHY,
            detail=f"qsize={bus.qsize}",
        ),
    )
    health.register(
        "robotics_interface",
        lambda: ComponentHealth(
            name="robotics_interface",
            state=HealthState.HEALTHY,
            detail="null_controller (deferred to phase 12)",
        ),
    )

    logger.info("Infraestructura base AKIS 2.0 inicializada")
    return AkisRuntime(
        settings=cfg,
        bus=bus,
        health=health,
        supervisor=supervisor,
        robotics=robotics,
    )


async def run_smoke_cycle(settings: AkisSettings | None = None) -> dict[str, object]:
    """Ejecuta un ciclo controlado de arranque, chequeo de salud y apagado limpio."""
    runtime = build_runtime(settings)
    await runtime.bus.start()
    await runtime.supervisor.start_all()
    snapshot = await runtime.health.evaluate_all()
    await runtime.supervisor.stop_all()
    await runtime.bus.stop(drain_timeout_s=runtime.settings.akis_shutdown_timeout_s)
    return snapshot


async def run_daemon(settings: Optional[AkisSettings] = None) -> None:
    """Ejecuta AKIS 2.0 como servicio interactivo continuo en la Radxa Rock 4D."""
    cfg = settings or get_settings()
    if cfg.akis_http_host not in ("127.0.0.1", "::1", "localhost") and not cfg.akis_api_token.get_secret_value():
        raise ValueError("AKIS_API_TOKEN obligatorio fuera de loopback")
    rt = build_runtime(cfg)
    logger = get_logger("daemon")

    async with AsyncExitStack() as stack:
        cache = AkisCacheDB(db_path=cfg.akis_cache_db_path, offline_ttl_s=cfg.akis_offline_permission_ttl_s)
        stack.push_async_callback(cache.close)
        await cache.initialize()
        outbox = LocalOutboxQueue(cache, max_retries=cfg.akis_outbox_max_retries)

        odonato_cog = OdonatoCognitiveClient(
            ollama_url=cfg.odonato_ollama_url,
            embedding_model=cfg.akis_semantic_embedding_model,
            embedding_dim=cfg.akis_semantic_embedding_dim,
            db_dsn=cfg.odonato_db_dsn.get_secret_value(),
            timeout_s=cfg.akis_remote_timeout_s,
        )
        stack.push_async_callback(odonato_cog.stop)
        await odonato_cog.start()

        reminders_svc = ReminderService(cache=cache)
        odonato_bio = OdonatoBiometricClient(
            api_url=cfg.odonato_api_url,
            db_dsn=cfg.odonato_db_dsn.get_secret_value(),
            timeout_s=cfg.akis_remote_timeout_s,
            embed_fn=odonato_cog.embed_text,
        )
        stack.push_async_callback(odonato_bio.stop)
        await odonato_bio.start()
        sync_svc = BiometricSyncService(remote=odonato_bio, cache=cache, outbox=outbox, reminders=reminders_svc)
        rt.health.register("biometric_sync", sync_svc.health_check)

        camera = GStreamerCameraService(
            primary_device=cfg.akis_camera_device,
            fallback_device=cfg.akis_camera_fallback_device,
            width=cfg.akis_camera_width,
            height=cfg.akis_camera_height,
            fps=cfg.akis_camera_fps,
            npu_size=cfg.akis_camera_npu_size,
            buffer_maxsize=cfg.akis_camera_buffer_maxsize,
            reconnect_delay_s=cfg.akis_camera_reconnect_delay_s,
            read_timeout_s=cfg.akis_camera_read_timeout_s,
        )
        rt.supervisor.register(camera)
        rt.health.register("camera", camera.health_check)

        spi_backend = ILI9488SpiBackend(
            spi_bus=cfg.akis_display_spi_bus,
            spi_device=cfg.akis_display_spi_device,
            spi_speed_hz=cfg.akis_display_spi_speed_hz,
            gpio_chip=cfg.akis_display_gpio_chip,
            rst_line=cfg.akis_display_rst_pin,
            dc_line=cfg.akis_display_dc_pin,
        )
        display = DisplayService(backend=spi_backend if cfg.akis_env == "production" else NullDisplayBackend())
        rt.supervisor.register(display)
        rt.health.register("display", display.health_check)

        touch_backend = (
            XPT2046SpiBackend(
                spi_bus=cfg.akis_touch_spi_bus,
                spi_device=cfg.akis_touch_spi_device,
                spi_speed_hz=cfg.akis_touch_spi_speed_hz,
                gpio_chip=cfg.akis_touch_gpio_chip,
                irq_pin=cfg.akis_touch_irq_pin,
                width=cfg.akis_display_width,
                height=cfg.akis_display_height,
                swap_xy=cfg.akis_touch_swap_xy,
                invert_x=cfg.akis_touch_invert_x,
                invert_y=cfg.akis_touch_invert_y,
            )
            if (cfg.akis_env == "production" and cfg.akis_touch_enabled)
            else NullTouchBackend()
        )

        async def _publish_touch_tap(pt: TouchPoint) -> None:
            await rt.bus.publish(
                Event(
                    topic="TOUCH_TAP",
                    payload={"x": pt.x, "y": pt.y, "raw_x": pt.raw_x, "raw_y": pt.raw_y},
                )
            )

        touch = TouchService(backend=touch_backend, on_tap=_publish_touch_tap)
        rt.supervisor.register(touch)
        rt.health.register("touch", touch.health_check)

        local_ollama = LocalOllamaClient(
            base_url=cfg.akis_local_ollama_url,
            model=cfg.akis_local_llm_model,
            timeout_s=cfg.akis_local_llm_timeout_s,
            max_concurrency=cfg.akis_local_ai_max_concurrency,
        )
        local_llm = (
            RkllmLocalClient(
                model_path=cfg.akis_rkllm_model_path,
                lib_path=cfg.akis_rkllm_lib_path,
                fallback_client=local_ollama,
            )
            if cfg.akis_rkllm_enabled
            else local_ollama
        )
        stack.push_async_callback(local_llm.stop)
        await local_llm.start()
        local_ai = LocalAIService(llm_client=local_llm, thermal_throttle_c=cfg.akis_thermal_throttle_c)
        rt.health.register("local_ai", local_ai.health_check)

        remote_llm = RemoteOdonatoLLMClient(
            base_url=cfg.odonato_ollama_url,
            model=cfg.akis_remote_llm_model,
            timeout_s=cfg.akis_remote_llm_timeout_s,
            failure_threshold=cfg.akis_circuit_breaker_failures,
            cooldown_s=cfg.akis_circuit_breaker_cooldown_s,
        )
        stack.push_async_callback(remote_llm.stop)
        await remote_llm.start()
        remote_tasks = RemoteTaskManager(remote_ai=remote_llm, bus=rt.bus)

        bridge = CognitiveContextBridge(
            cache=cache,
            outbox=outbox,
            remote=odonato_cog,
            top_k=cfg.akis_memory_top_k,
            min_similarity=cfg.akis_memory_min_similarity,
        )
        orchestrator = ConversationOrchestrator(
            router=QueryRouter(),
            short_term=ShortTermMemory(max_turns=cfg.akis_short_term_turns),
            local_ai=local_ai,
            cognitive_bridge=bridge,
            remote_tasks=remote_tasks,
            is_odonato_online_fn=lambda: sync_svc.is_online and not remote_llm.is_circuit_open(),
            prefer_remote_when_online=cfg.akis_prefer_odonato_for_reasoning,
        )

        capture = AlsaAudioCapture(
            device=cfg.akis_audio_capture_device,
            fallback_device=cfg.akis_audio_capture_fallback,
            sample_rate=cfg.akis_audio_sample_rate,
        )
        vad = SileroVAD(
            model_path=cfg.akis_silero_vad_model_path,
            threshold=cfg.akis_silero_vad_threshold,
            fallback_vad=EnergyVAD(rms_threshold=cfg.akis_vad_rms_threshold),
        )
        turns = VoiceTurnManager(
            sample_rate=cfg.akis_audio_sample_rate,
            silence_timeout_s=cfg.akis_vad_silence_timeout_s,
            barge_in_frames=8,
        )
        cli_stt = WhisperCliSTT(binary=cfg.akis_stt_binary, model_path=cfg.akis_stt_model_path)
        stt = (
            HybridWhisperRknnSTT(
                model_dir=cfg.akis_stt_rknn_dir,
                fallback_stt=cli_stt,
                python_binary=cfg.akis_stt_python_binary,
            )
            if cfg.akis_stt_rknn_dir
            else cli_stt
        )
        tts = PiperTTS(
            model_path=cfg.akis_tts_model_path,
            playback_device=cfg.akis_audio_playback_device,
            fallback_playback_device=cfg.akis_audio_playback_fallback,
            piper_binary=cfg.akis_tts_binary,
        )
        voice = VoicePipelineService(
            capture=capture,
            vad=vad,
            turns=turns,
            stt=stt,
            tts=tts,
            bus=rt.bus,
            sample_rate=cfg.akis_audio_sample_rate,
            wake_word=cfg.akis_wake_word,
            followup_window_s=cfg.akis_wake_followup_s,
        )

        detector = RetinaFaceRKNNDetector(model_path=cfg.akis_retinaface_model_path, conf_threshold=cfg.akis_face_detection_threshold)
        coordinator = AkisInteractiveCoordinator(
            bus=rt.bus,
            orchestrator=orchestrator,
            display=display,
            sessions=IdentitySessionManager(cache=cache, session_ttl_s=cfg.akis_identity_session_ttl_s),
            cache=cache,
            sync_svc=sync_svc,
            routines=RoutineManager(),
            reminders=reminders_svc,
            voice=voice,
            camera=camera,
            detector=detector,
            face_extractor=FaceApiExtractor(
                models_dir=cfg.akis_face_api_models_dir,
                modules_dir=cfg.akis_face_api_modules_dir,
            ),
            quality=FaceQualityAssessor(min_face_px=cfg.akis_face_min_px),
            liveness=PassiveLivenessEvaluator(),
            matcher=BiometricMatcher(
                cosine_threshold=cfg.akis_face_cosine_threshold,
                l2_threshold=cfg.akis_face_l2_threshold,
            ),
        )

        def _backend_diagnostics() -> dict[str, dict[str, str]]:
            llm_dev = local_llm.active_device()
            llm_reason = (
                "rkllm_active"
                if llm_dev == "npu"
                else ("rkllm_disabled_in_config" if not cfg.akis_rkllm_enabled else "rkllm_unavailable_or_missing_model")
            )
            stt_is_rknn = isinstance(stt, HybridWhisperRknnSTT) and stt.python_binary is not None and stt._has_model_files()
            stt_reason = "whisper_rknn_npu" if stt_is_rknn else "missing_rknnlite_onnxruntime_or_model_dir"
            vad_is_silero = (not vad._disabled) and (vad.python_binary is not None) and vad.model_path.exists()
            vad_reason = "silero_onnx_active" if vad_is_silero else "missing_onnxruntime_or_silero_model"
            return {
                "local_ai": {"backend": llm_dev, "reason": llm_reason},
                "stt": {"backend": "npu+onnx" if stt_is_rknn else "cpu", "reason": stt_reason},
                "vision": {
                    "backend": "npu" if detector.is_ready else "disabled",
                    "reason": "retinaface_rknn_npu" if detector.is_ready else "rknnlite_or_model_unavailable",
                },
                "vad": {"backend": "cpu_onnx" if vad_is_silero else "cpu_energy", "reason": vad_reason},
                "tts": {"backend": "cpu_onnx", "reason": "piper_tts"},
                "robotics": {"backend": "null", "reason": "deferred_to_phase_12"},
            }

        async def _http_chat_handler(text: str, speak: bool) -> dict:
            use_tablet_audio = bool(speak and coordinator.is_tablet_mode())
            http_guest = ActiveSession(
                person_id="http-guest",
                display_name="Invitado HTTP",
                role="guest",
                state=IdentityState.UNKNOWN,
                expires_at=datetime.now(timezone.utc) + timedelta(minutes=1),
            )
            chat_sess = (
                coordinator.tablet_sessions.refresh_current()
                if coordinator.is_tablet_mode()
                else None
            ) or http_guest
            result = await coordinator.handle_user_text(
                text,
                speak=(speak and not use_tablet_audio),
                use_live_camera_session=False,
                session_override=chat_sess,
            )
            tid = result.get("remote_task_id")
            if tid:
                record = await remote_tasks.wait_result(tid)
                if record and record.state.value == "completed":
                    result.update(reply=record.response_text, source="odonato")
                else:
                    result.update(reply="No pude completar la consulta remota.", source="local")
            if use_tablet_audio and result.get("reply"):
                result["audio_wav_b64"] = await coordinator.synthesize_wav_b64(str(result["reply"]))
            return result

        is_non_loopback = cfg.akis_http_host not in ("127.0.0.1", "::1", "localhost")
        app = create_akis_http_app(
            health_eval_fn=rt.health.evaluate_all,
            chat_handler_fn=_http_chat_handler,
            api_token=cfg.akis_api_token.get_secret_value(),
            require_token=is_non_loopback,
            backend_info_fn=_backend_diagnostics,
            kiosk_state_fn=coordinator.kiosk_state,
            kiosk_action_fn=coordinator.handle_kiosk_action,
            photos_list_fn=coordinator.list_vision_photos,
            photo_path_fn=coordinator.get_vision_photo_path,
            tablet_frame_fn=coordinator.process_tablet_frame,
            tablet_audio_fn=coordinator.process_tablet_audio,
            tablet_audio_stream_fn=coordinator.process_tablet_audio_stream,
            enroll_fn=coordinator.enroll_user_from_tablet,
        )
        uv_config = uvicorn.Config(app, host=cfg.akis_http_host, port=cfg.akis_http_port, log_level="warning")
        server = uvicorn.Server(uv_config)

        ssl_cert = Path(os.getenv("AKIS_SSL_CERT", "data/certs/akis.crt"))
        ssl_key = Path(os.getenv("AKIS_SSL_KEY", "data/certs/akis.key"))
        https_port = int(os.getenv("AKIS_HTTPS_PORT", "8443"))
        ssl_server: Optional[uvicorn.Server] = None
        if ssl_cert.is_file() and ssl_key.is_file():
            ssl_config = uvicorn.Config(
                app,
                host=cfg.akis_http_host,
                port=https_port,
                ssl_certfile=str(ssl_cert),
                ssl_keyfile=str(ssl_key),
                log_level="warning",
            )
            ssl_server = uvicorn.Server(ssl_config)
            logger.info(f"API HTTPS/Kiosko habilitada en https://{cfg.akis_http_host}:{https_port}")

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop_event.set)

        async def _sync_loop() -> None:
            while not stop_event.is_set():
                try:
                    await sync_svc.sync_once()
                except Exception as exc:
                    logger.warning(f"Sync periódico en modo offline: {exc}")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=cfg.akis_sync_interval_s)
                except asyncio.TimeoutError:
                    pass

        stack.push_async_callback(rt.bus.stop, drain_timeout_s=cfg.akis_shutdown_timeout_s)
        await rt.bus.start()
        stack.push_async_callback(rt.supervisor.stop_all)
        await rt.supervisor.start_all()
        stack.push_async_callback(coordinator.stop)
        await coordinator.start()
        stack.push_async_callback(remote_tasks.cancel_all)
        warmup_task = asyncio.create_task(local_ollama.warm_up(), name="akis-ollama-warmup") if local_llm.active_device() != "npu" else None
        sync_task = asyncio.create_task(_sync_loop(), name="akis-sync-loop")
        http_task = asyncio.create_task(server.serve(), name="akis-http-server")
        https_task = (
            asyncio.create_task(ssl_server.serve(), name="akis-https-server")
            if ssl_server is not None
            else None
        )
        logger.info(f"AKIS 2.0 interactivo activo en http://{cfg.akis_http_host}:{cfg.akis_http_port}")

        stop_task = asyncio.create_task(stop_event.wait(), name="akis-stop-wait")
        try:
            done, _ = await asyncio.wait({stop_task, http_task}, return_when=asyncio.FIRST_COMPLETED)
            if http_task in done:
                await http_task
                if not stop_event.is_set() and not server.should_exit:
                    raise RuntimeError("Servidor HTTP terminó inesperadamente")
        finally:
            server.should_exit = True
            if ssl_server is not None:
                ssl_server.should_exit = True
            stop_task.cancel()
            sync_task.cancel()
            if warmup_task is not None:
                warmup_task.cancel()
            await asyncio.gather(stop_task, sync_task, *([warmup_task] if warmup_task is not None else []), return_exceptions=True)
            try:
                await asyncio.wait_for(http_task, timeout=cfg.akis_shutdown_timeout_s)
                if https_task is not None:
                    await asyncio.wait_for(https_task, timeout=cfg.akis_shutdown_timeout_s)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)
            logger.info("AKIS 2.0: cerrando servicios")


def main() -> None:
    parser = argparse.ArgumentParser(description="AKIS 2.0")
    parser.add_argument("--smoke", action="store_true", help="Prueba de infraestructura sin hardware ni red")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(asyncio.run(run_smoke_cycle()), ensure_ascii=False, indent=2))
    else:
        asyncio.run(run_daemon())


if __name__ == "__main__":
    main()
