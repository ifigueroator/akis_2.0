# Reporte de Validación — Etapa 5 (Hardware Radxa ROCK 4D + Odonato Real)

**Fecha:** 26 de diciembre de 2026  
**Dispositivo:** Radxa ROCK 4D (`192.168.1.42`, `akis2.service` activo)  
**Servidor Odonato:** `192.168.1.35` (PostgreSQL `5432`, API `3000`, Ollama `11434`)

---

## 1. Pruebas Automatizadas en la Radxa (con `.env` y `ODONATO_DB_DSN` reales)

- **Unitarias (`pytest tests/unit/ -q`):** **78 passed**, 0 failed (5 warnings).
- **Integración real + Rendimiento (`pytest tests/integration tests/performance -v`):** **4 passed**, 0 failed (`4.92 s`):
  - `test_e2e_intelligent_system_online_offline_and_recovery`: **PASSED**
  - `test_odonato_readonly_snapshot_and_cache_rebuild` (PostgreSQL real `192.168.1.35`): **PASSED**
  - `test_odonato_1536d_embedding_and_cognitive_lookup` (embeddings `1536D` + PostgreSQL real): **PASSED**
  - `test_pipeline_latency_percentiles_and_bounded_memory`: **PASSED**

---

## 2. Mediciones Reales de Conectividad y Latencia con Odonato (`192.168.1.35`)

- **Snapshot biométrico/cognitivo completo (`fetch_biometric_snapshot`):** **`20.0 ms`**
  - Registros sincronizados: `users=4`, `user_face_encodings=3`, `profiles=4` (incluyendo `auto_memory_consent`), `reminders=1`.
- **LLM remoto (`gemma3:4b-it-qat` en `192.168.1.35:11434`):** **`4392.0 ms`** (`'7 por 8 es 56.'`).
- **Endpoint `/health` local en Radxa (`http://127.0.0.1:8080/health`):** `status: "healthy"` (`event_bus`, `robotics_interface`, `biometric_sync`, `camera`, `display`, `touch`, `local_ai`).

---

## 3. Telemetría Real de Hardware en la Radxa (todos los servicios activos)

- **Memoria RAM (`free -h`):** `5.8 GiB` total | **`2.6 GiB` usada** | **`3.2 GiB` disponible** | `0 B` swap.
- **Consumo RSS por proceso activo de AKIS:**
  - `src.main` (RKLLM `Qwen2.5-1.5B` + `RetinaFace` NPU + coordinador): `1226 MB`
  - `whisper_rknn_worker.py` (`whisper_base_rknn`): `665 MB`
  - `piper_worker.py` (`es_MX-claude-high.onnx`): `316 MB`
  - `face_api_worker.js` (Node WASM 128D): `262 MB`
  - `silero_vad_worker.py`: `70 MB`
  - `gst-launch-1.0` (cámara `/dev/video20`, `640x480@10fps`): `16 MB`
- **Temperaturas medidas:**
  - `soc-thermal`: `39.8 °C` | `npu-thermal`: `39.8 °C` | `bigcore-thermal`: `40.7 °C` | `little-core-thermal`: `41.6 °C`

---

## 4. Qué falta para cerrar el 100% de la Etapa 5
- **Prueba sostenida (24–72 h):** dejar `akis2.service` encendido de corrido y revisar al final que la RAM se mantenga estable (`~2.6–3.0 GiB`) sin fugas de memoria ni reinicios.
- **Consolidación en GitHub:** hacer merge de `feat/integracion-2.0.2` hacia `main` y `git push origin main` cuando confirmes.

