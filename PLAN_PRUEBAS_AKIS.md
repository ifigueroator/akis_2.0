# Plan de Pruebas y Validación — AKIS Integrado

Diferencia explícitamente entre pruebas automatizadas en entorno simulado, pruebas de integración con PostgreSQL real y validación física en Radxa ROCK 4D.

---

## 1. Suite Automatizada (Unitaria + Regresión + Rendimiento)
Ejecutar después de cada etapa de integración:
- `pytest tests/unit tests/performance -q`
- **Cobertura obligatoria:**
  - Toda la suite de 87+ pruebas unitarias de AKIS 2.0.2 + las pruebas de `touch.py`, UI moderna (`IA: RADXA`/`IA: ODONATO`, `BIEN`/`MAL`, `PROACTIVO: ON/OFF`), `fast_path` de fechas específicas, `recall` (`"lo que hablamos"`) y `ProactiveCompanion`.
  - Regresión de `liveness` multi-frame (1.º frame rechazado, 2.º frame con movimiento aprobado).
  - Regresión de `cache_db` asegurando que `response_feedback` y `sync_meta` (`proactive_enabled`) sobreviven a `apply_biometric_snapshot()` y migraciones.

## 2. Integración Real con Odonato (`ODONATO_DB_DSN` de prueba)
*No ejecutar contra datos productivos sin respaldo.*
1. Snapshot completo (`users`, `user_face_encodings`, `user_cognitive_profiles` incluyendo `auto_memory_consent`, `reminders`).
2. Revocación de usuario en Odonato $\rightarrow$ verificación de purga en SQLite y rechazo inmediato en `require_permission()`.
3. Cambio de `is_learning_paused` y `auto_memory_consent` $\rightarrow$ cancelación de eventos pendientes en `outbox_events`.
4. Inserción idempotente y recuperación tras caída de red/PostgreSQL.
5. Enrutamiento directo a `gemma3:4b-it-qat` en `192.168.1.35:11434` y fallback automático a NPU local al simular caída de Odonato.

## 3. Pruebas en Hardware Real (Radxa ROCK 4D)
| Área | Qué verificar | Criterio de aceptación |
|---|---|---|
| **Arranque y apagado** | Inicio vía `systemd`, botón `APAGAR` (2 toques) | Arranque limpio `< 20 s`; apagado ordenado sin corrupción de SQLite. |
| **Cámara y Visión NPU** | `GStreamer` (`/dev/video20`), `RetinaFace_mobile320.rknn`, `face_api` | Reconoce y cambia entre `Iván` y `Carolina`; falla simulada de cámara recupera sin colgar el loop. |
| **Biometría 1:1** | Foto impresa/pantalla vs. persona real mirando a cámara | Foto rechazada por `liveness` multi-frame; persona real autenticada en `<= 6` intentos. |
| **Audio, Mic y STT** | C925e + `SileroVAD` + `whisper_base_rknn` + Bluetooth `EC713` | Activa con `"Robot"`, transcribe fechas y frases en español con latencia STT `< 2 s`; barge-in detiene TTS. |
| **Pantalla TFT y Tacto** | `ILI9488` (`/dev/spidev1.0`) + `XPT2046` (`/dev/spidev1.1`) | Render `< 20 ms`; todos los botones (`- VOL`, `+ VOL`, `APAGAR`, `BIEN`, `MAL`, `PROACTIVO`) responden al dedo. |
| **Modo Proactivo** | `PROACTIVO: ON` vs `OFF`, respuesta sin `"Robot"` | Solo habla en `ON` con usuario presente; respuesta directa mantiene contexto en `short_term`. |
| **Carga sostenida (24–72 h)** | Concurrencia voz + cámara + RKLLM + Odonato | RAM estable `< 4.5 GiB` (sin swap thrashing), temperatura SoC segura, cero fugas de procesos hijos. |

