# Auditoría Comparativa Integral — AKIS Operativo (Radxa) vs. AKIS 2.0.2

**Fecha:** 26 de diciembre de 2026  
**Fuentes comparadas:**
1. **AKIS Operativo en Radxa ROCK 4D** (`/home/radxa/akis-2.0`, servicio `akis2.service` activo).
2. **Repositorio Git local** (`/home/ivan/Documentos/akis-2.0`, rama `main`, commit `d9deda4`).
3. **Paquete auditado externo** `akis-2.0.2-corregido.zip` e `INFORME_AUDITORIA_AKIS_2.0.2.md` (derivado de `akis-2.0.1.zip`).

---

## 1. Dictamen Técnico Ejecutivo

**Conclusión:** **AKIS 2.0.2 debe integrarse PARCIALMENTE (cherry-pick controlado por fases) sobre la base operativa actual de la Radxa, NO mediante reemplazo completo.**

### Por qué NO reemplazar directamente con AKIS 2.0.2
1. **Pérdida de funcionalidades operativas posteriores a AKIS 2.0.1:** AKIS 2.0.2 parte de `akis-2.0.1.zip` y carece de todo el desarrollo reciente validado en la Radxa:
   - Driver táctil SPI XPT2046 y `TouchService` (`src/display/touch.py`).
   - Interfaz TFT moderna `480x320` con indicador `IA: RADXA` / `IA: ODONATO` y botones táctiles `- VOL`, `+ VOL`, `APAGAR`, `BIEN`, `MAL`, `PROACTIVO: ON/OFF`.
   - Bucle de feedback `response_feedback` en SQLite y aprendizaje en contexto.
   - Módulo de acompañamiento proactivo (`src/cognitive/proactive.py`).
   - Enrutamiento directo a Odonato con respaldo automático en NPU local (`prefer_remote_when_online`).
   - Mejoras de Whisper RKNN (`<|startofprev|>`, normalización DC/amplitud, variantes wake word) y `fast_path.py` para fechas específicas.
   - Cambio dinámico de usuario en `_vision_loop` (`Iván` $\leftrightarrow$ `Carolina`).
2. **Regresión funcional grave por `akis_allow_passive_auth = False`:** AKIS 2.0.2 deshabilita por defecto `verify_current_user_1to1()`, lo que bloquearía por completo en producción el guardado de recuerdos, consulta de historial pasado y lectura de recordatorios personales.

### Por qué SÍ integrar selectivamente sus mejoras
AKIS 2.0.2 aporta **correcciones reales y necesarias** de seguridad, concurrencia y estabilidad que hoy faltan en la Radxa:
- Exclusión mutua y transacciones `BEGIN IMMEDIATE` en SQLite (`cache_operation`, `apply_biometric_snapshot`, `outbox._flush_lock`).
- Corrección de comparación biométrica multi-plantilla (`matcher.py`), correlación por `req_id` en `face_api_bridge.py` y caducidad no renovable de `AUTHENTICATED` (`session.py`).
- Aislamiento estricto en `bridge.py` (no exponer biografía/hechos a `KNOWN`, validar `user_id` y `expires_at` de Odonato).
- Estabilidad de subprocesos y memoria (`events.py`, `camera/service.py`, `rkllm_local.py`, `tts_piper.py`, `silero_vad.py`, `http_api.py`).

---

## 2. Inventario y Mapa Comparativo de Arquitecturas

| Capa | AKIS Operativo (Radxa Live) | AKIS 2.0.2 (ZIP) | Diferencia clave |
|---|---|---|---|
| **Entrada y ciclo de vida** | `src/main.py` (con `TouchService` y `prefer_remote_when_online`) | `src/main.py` (con `AsyncExitStack`, rollback de supervisor y `allow_passive_auth=False`) | 2.0.2 es más seguro en arranque/cierre; Radxa tiene wiring de touch y Odonato-first. |
| **Biometría y sesiones** | Cambio multiusuario en `_vision_loop` + `Soy <nombre>` 1:1 | `session.py` con TTL no renovable para `AUTHENTICATED`, `matcher.py` anti-colisión, `face_api_bridge.py` con `req_id`, `liveness.py` multi-frame | **2.0.2 es muy superior** en seguridad, pero `allow_passive_auth=False` requiere alternativa accesible. |
| **Memoria y SQLite** | Tabla `response_feedback` + `sync_meta` (`proactive_enabled`) | `cache_operation` + `BEGIN IMMEDIATE`, `apply_biometric_snapshot` atómico, permisos `0600`, `outbox._flush_lock` | **2.0.2 es superior** en integridad transaccional; preservar `response_feedback`. |
| **Cognitivo y Odonato** | `fast_path.py` fechas específicas, `recall.py` (`lo que hablamos`), `proactive.py`, Odonato-first | `bridge.py` valida expiración/dueno, `odonato_memory.py` filtra `expires_at`, `client.py` lee `auto_memory_consent` (`trust_env=False`) | Complementarios: `odonato_db` ya tiene `auto_memory_consent` (`0002_fair_shocker.sql`). |
| **Audio y STT/TTS** | `whisper_rknn_worker.py` con `<|startofprev|>` y normalización; `pipeline.py` con alias wake-word | `silero_vad.py` con `select`/deadline, `tts_piper.py` con límites PCM y `DEVNULL`, `stt_rknn.py` con kill en cancelación | Complementarios: mantener mejoras de español de Radxa + resiliencia de procesos de 2.0.2. |
| **Pantalla y Tacto** | `touch.py` (XPT2046), UI moderna con anillos, `IA: RADXA/ODONATO`, `BIEN/MAL`, `PROACTIVO`, volumen y `APAGAR` | UI básica original sin `touch.py` | **Radxa Live es muy superior**; conservar íntegro. |
| **NPU y Hardware** | `RetinaFace` RKNN + `Whisper` RKNN + `Qwen2.5-1.5B` RKLLM (`5.8 GiB` RAM, `3.0 GiB` libres) | `rkllm_local.py` con `shield` y lock en `destroy`, `camera/service.py` con `to_thread` y `DEVNULL`, dimensiones fijas (`320`, `1536`) | **2.0.2 mejora estabilidad**; ninguno tiene aún scheduler NPU unificado. |

---

## 3. Validación Independiente del Informe y Pruebas (Fase 3)

Se ejecutó la suite de `akis-2.0.2` de forma independiente en `/tmp/akis-2.0.2-audit/akis-2.0.2` con dependencias reales instaladas (`asyncpg 0.32.0`, `httpx`, `numpy`, `PIL`):
- **Comando:** `pytest tests/unit tests/integration tests/performance -q`
- **Resultado observado:** **`89 passed, 2 skipped, 1 warning in 4.26s`**.
- **Alcance real:**
  - Las 89 pruebas aprobadas corresponden a pruebas unitarias, 1 integración simulada y 1 rendimiento.
  - **2 pruebas de integración real con PostgreSQL se saltaron (`skipped`)** al no configurarse `ODONATO_DB_DSN`.
  - **Las pruebas de `tests/hardware/` no fueron ejecutadas** en 2.0.2 (no hubo validación en Radxa ni con cámara/micrófono/NPU reales).

---

## 4. Evaluación de Biometría, NPU y Aprendizaje Adaptativo (Fases 4, 6 y 7)

### Reconocimiento facial y autenticación 1:1 (Fase 4)
- **Decisión de 2.0.2 (`allow_passive_auth=False`):** técnicamente honesta frente a ataques de foto/pantalla, pero inaceptable como solución final porque inutiliza funciones clave para el adulto mayor.
- **Solución recomendada sin reducir seguridad:** habilitar `liveness` multi-frame real (no aprobar en frame 1, como hace 2.0.2) + **confirmación combinada accesible** (rostro 1:1 + toque en pantalla o frase hablada explícita en el turno) para elevar a `AUTHENTICATED` con TTL corto no renovable (`60–120 s`).

### NPU de 6 TOPS (Fase 6)
- Medición real en Radxa con `akis2.service` activo: `5.8 GiB` RAM total, `2.8 GiB` usados, `3.0 GiB` disponibles.
- Componentes confirmados en NPU: `RetinaFace_mobile320.rknn` (`NPU_CORE_0`), `whisper_base_rknn` encoder (`NPU_CORE_0`, `~1.28 s`), `Qwen2.5-1.5B-Instruct.rkllm` (`1.3 GB`, `W4A16`, 2 cores NPU). `face_api` (Node/WASM), `SileroVAD` (ONNX) y `PiperTTS` (ONNX) corren en CPU.
- **Cuidado:** `RetinaFace` y `Whisper` usan `NPU_CORE_0` sin árbitro compartido; a mediano plazo conviene un lock/scheduler ligero entre visión y voz en NPU.

### Aprendizaje adaptativo (Fase 7)
- Diferencia arquitectónica clara: hoy AKIS tiene **memoria persistente** (`robot_memories`), **RAG semántico** (Odonato 1536D), **reglas** (`fast_path`/`router`) y **feedback en prompt** (`response_feedback` con `BIEN`/`MAL`). No tiene aún un algoritmo de RL entrenado ni bandit contextual.
- Las políticas de **dosis médicas, privacidad, autenticación y apagado/robótica** deben quedar **estrictamente fuera** de cualquier adaptación automática.

