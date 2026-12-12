# Manual de Operación y Validación — AKIS 2.0 (Fase 11)

## 1. Operación y arranque
1. Configurar `.env` a partir de `.env.example` (nunca versionar `.env` ni exponer `ODONATO_DB_DSN` / `AKIS_API_TOKEN` en logs).
2. En la Radxa Rock 4D (`aarch64`, Python 3.11.2):
   - Activar entorno virtual con acceso a `rknnlite` del sistema (`/usr/lib/python3/dist-packages`).
   - Ejecutar `python -m src.main` para verificar arranque limpio y estado de salud.
3. Modo offline: si Odonato (`192.168.1.35`) no está disponible, AKIS opera con `data/akis_cache.db` (caché reconstruible), recordatorios locales, voz local (`whisper-cli` + `piper`) y `LocalAIService` (`qwen2.5:1.5b`). Al volver la red, `BiometricSyncService` purga revocados y drena `outbox_events`.

## 2. Límites conocidos y seguridad
- **Robótica física**: deshabilitada (`akis_robotics_enabled=False`) con `NullRoboticsController` hasta aprobar **Fase 12 (ESP32-S3 N16R8)**.
- **Biometría**: `KNOWN` (1:N) no otorga acceso a acciones sensibles; se requiere `AUTHENTICATED` (1:1) + `liveness`.
- **Térmica / RAM**: concurrencia LLM local fijada en `1`, `num_ctx=4096`, protección térmica a `75.0 °C`.
- **Prueba extendida 24h en Radxa**: ejecutar el ciclo continuo con monitoreo de `SystemTelemetryReader` (`/sys/class/thermal`, `/proc/meminfo`) antes de pasar a operación doméstica supervisada en Fase 13.

