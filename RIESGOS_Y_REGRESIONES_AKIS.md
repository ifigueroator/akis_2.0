# Riesgos y Regresiones Detectadas — AKIS 2.0.2 vs. Operativo

---

## 1. Regresiones críticas si se reemplazara con AKIS 2.0.2 sin filtrar
1. **Bloqueo total de funciones personales (`akis_allow_passive_auth = False`):** deshabilita `verify_current_user_1to1()`, impidiendo guardar recuerdos, consultar conversaciones pasadas y leer recordatorios por voz.
2. **Pérdida del hardware táctil y nueva UI (`src/display/`):** desaparecen `touch.py`, los botones físicos en pantalla (`- VOL`, `+ VOL`, `APAGAR`, `BIEN`, `MAL`, `PROACTIVO: ON/OFF`) y el identificador `IA: RADXA / IA: ODONATO`.
3. **Pérdida de memoria de feedback RL (`response_feedback`):** `cache_db.py` de 2.0.2 no incluye esta tabla.
4. **Pérdida del Modo Proactivo (`src/cognitive/proactive.py`):** desaparece la iniciativa conversacional y su persistencia en `sync_meta`.
5. **Regresión en calidad de voz y respuestas (`whisper_rknn_worker.py`, `fast_path.py`, `orchestrator.py`):** volver al código 2.0.1/2.0.2 haría perder el prompt `<|startofprev|>`, la normalización de audio lejano, los alias de `"robot"`, el cálculo exacto de fechas futuras y el enrutamiento directo a Odonato (volviendo a respuestas lentas y erróneas del `1.5B`).
6. **Pérdida de configuración Bluetooth y micrófono por defecto:** 2.0.2 deja `akis_bt_mac=""` y `akis_audio_capture_device="plughw:CARD=J10,DEV=0"`.

## 2. Riesgos técnicos al integrar mejoras de AKIS 2.0.2 (y cómo mitigarlos)
1. **Interacción `liveness.py` (primer frame `False`) con `_vision_loop` y `verify_current_user_1to1`:**
   - *Riesgo:* si entre llamadas se reinicia `liveness` o solo se evalúa 1 frame, siempre fallará.
   - *Mitigación:* no llamar `liveness.reset()` dentro del bucle normal cuando hay rostro continuo, y asegurar que `verify_current_user_1to1` evalúe varios frames consecutivos (`0.2 s` entre ellos) antes de decidir.
2. **Condiciones de carrera entre NPU `RetinaFace` y `Whisper` (`NPU_CORE_0`):**
   - *Riesgo:* ambos usan `NPU_CORE_0`; bajo carga simultánea pueden competir por memoria/latencia.
   - *Mitigación:* mantener `turn_lock` pausando `_vision_loop` durante turnos de voz activos (ya presente) y planificar un árbitro NPU en fase de optimización.
3. **Privacidad y seguridad con adultos mayores (riesgos aún abiertos en ambas versiones):**
   - `liveness` pasivo por diferencia de píxeles entre 2 frames sigue siendo vulnerable a un video reproducido en un celular; no debe presentarse como biometría de grado bancario.
   - `AlertEscalationService` aún no tiene canal real verificado (WhatsApp/Telegram/cuidador) ni detección de caídas validada; no usar como sistema único de emergencia médica.
   - `akis_cache.db` tiene permisos `0600` (con el parche 2.0.2), pero no cifrado en reposo.

