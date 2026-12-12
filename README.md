# AKIS 2.0

Robot asistente inteligente para el acompañamiento de adultos mayores (Radxa Rock 4D · NPU 6 TOPS · Odonato).

Proyecto construido **desde cero** siguiendo `Documento_Maestro_AKIS.pdf` y `Plan_Desarrollo_AKIS_2.0_por_Fases.pdf`.

## Estado actual
- **Fase 0**: Auditoría completada (hardware Radxa Rock 4D `aarch64`, `librknnrt 2.3.0`, `rknnlite 2.3.0`, `odonato_db` PostgreSQL 16.15 + pgvector 0.8.7).
- **Fase 1**: Arquitectura base e infraestructura (configuración, logs estructurados, errores, health checks, bus de eventos acotado con prioridades, supervisión, contratos e interfaces).

## Reglas arquitectónicas
- `odonato_db` es la fuente de verdad y **no se modifica su esquema**.
- `akis_cache.db` es una caché local reconstruible.
- La robótica física (`ESP32-S3 N16R8`) queda pospuesta hasta la Fase 12; en fases anteriores solo existen contratos en `src/interfaces/robotics.py`.

## Ejecución de pruebas (Fase 1)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q
```

