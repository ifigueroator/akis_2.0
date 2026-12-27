# Plan de Integración por Etapas — AKIS 2.0.2 sobre Base Operativa

**Estrategia:** Integración incremental (**cherry-pick**) sobre la base operativa actual de la Radxa (`akis-2.0` + funcionalidades de pantalla táctil, UI, RL y modo proactivo), manteniendo respaldo completo y rollback en cada etapa.

---

## Preparación previa (antes de tocar código)
1. **Respaldo completo:** copiar `/home/radxa/akis-2.0` (`src/`, `config/`, `tests/`, `data/akis_cache.db`, `.env`) a `/home/radxa/backups/akis-pre-2.0.2-<fecha>/` y sincronizar la versión operativa de Radxa a una rama nueva en Git (`git checkout -b feat/integracion-2.0.2`).
2. **Conservar intactos:** carpeta `models/`, `.venv/`, `.env`, configuraciones de Bluetooth (`EC713`), micrófono (`C925e`), overlay SPI `/boot/dtbo/rk3576-spi1-m0-cs0-cs1-spidev.dtbo` y esquema de `odonato_db`.

---

## Etapa 1 — Correcciones críticas de seguridad y biometría (Prioridad 1)
- **Archivos:** `src/biometrics/session.py`, `src/biometrics/matcher.py`, `src/biometrics/face_api_bridge.py`, `src/biometrics/liveness.py`, `src/core/http_api.py`, `src/cognitive/bridge.py`, `src/cognitive/odonato_memory.py`.
- **Acciones:**
  - Portar caducidad no renovable de `AUTHENTICATED` y validación de `liveness_verified` en `session.py`.
  - Portar comparación contra competidor distinto (`person_id != best_ident.person_id`) y validación `isfinite` en `matcher.py`.
  - Portar correlación `req_id` + reinicio seguro en `face_api_bridge.py`.
  - Portar restricción `KNOWN` (solo tono/verborrea) y verificación de `expires_at` / `user_id` en `bridge.py` y `odonato_memory.py`.
  - Portar `compare_digest` UTF-8 y rechazo de texto vacío en `http_api.py`.
  - **Biometría 1:1 accesible:** en lugar de bloquear con `allow_passive_auth=False`, activar `liveness` multi-frame (exigiendo ≥2 frames en `verify_current_user_1to1` y `_vision_loop`) + confirmación explícita en el turno (`"Soy <nombre>"` o frase de memoria/recuerdo).

## Etapa 2 — Integridad, persistencia y recordatorios (Prioridad 2–3)
- **Archivos:** `src/memory/cache_db.py`, `src/memory/outbox.py`, `src/odonato_client/client.py`, `src/odonato_client/sync.py`, `src/routines/reminders.py`.
- **Acciones:**
  - Integrar `@cache_operation(write=...)`, `BEGIN IMMEDIATE`, `apply_biometric_snapshot()`, permisos `0600` e índices en `cache_db.py` **preservando la tabla `response_feedback` y sus métodos**.
  - Integrar `_flush_lock` en `outbox.py`, `trust_env=False` y lectura de `profiles` (`auto_memory_consent`) en `client.py`, y `sync_reminders(..., replace=True)` + `last_attempt_date` en `sync.py` y `reminders.py`.

## Etapa 3 — Estabilidad, concurrencia y recursos (Prioridad 4–5)
- **Archivos:** `src/core/events.py`, `src/core/tasks.py`, `src/camera/service.py`, `src/ai_local/rkllm_local.py`, `src/audio/silero_vad.py`, `src/speech/tts_piper.py`, `src/speech/stt_rknn.py`, `src/speech/pipeline.py`, `src/main.py`, `config/settings.py`.
- **Acciones:**
  - Integrar `task_done()` en `events.py`, rollback de `ServiceSupervisor` y `AsyncExitStack` en `main.py`.
  - Integrar `stderr=DEVNULL` y limpieza de buffer en `camera/service.py` y `tts_piper.py`.
  - Integrar `asyncio.shield` y lock de `rkllm_destroy` en `rkllm_local.py`.
  - Integrar deadline `select` en `silero_vad.py` y cálculo real de duración PCM en `speech/pipeline.py` **manteniendo los alias de wake-word en español**.
  - Conservar íntegros `whisper_rknn_worker.py` (con `<|startofprev|>` y normalización), `fast_path.py` (fechas), `display/*` (`touch.py`, UI moderna) y `proactive.py`.

## Etapa 4 — Integración cognitiva y aprendizaje adaptativo (Prioridad 6–7)
- **Archivos:** `src/cognitive/orchestrator.py`, `src/cognitive/recall.py`, `src/coordinator.py`.
- **Acciones:**
  - Conservar `prefer_remote_when_online` con fallback automático al NPU local, `ProactiveCompanion` y `BIEN`/`MAL`.
  - Combinar mejoras de dueño/TTL de `recall.py` con `"lo que hablamos"`.
  - Mantener políticas médicas, de privacidad y seguridad excluidas de cualquier ajuste por feedback.

## Etapa 5 — Validación en hardware real y cierre (Prioridad 8 — Robótica al final)
- Ejecutar el `PLAN_PRUEBAS_AKIS.md` completo sobre la Radxa ROCK 4D con Odonato real antes de declarar versión estable.
- Mantener `NullRoboticsController`; evaluar ESP32-S3 N16R8 únicamente después de estabilizar el sistema base.

