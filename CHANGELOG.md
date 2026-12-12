# Changelog

## [2.0.0-alpha.1] - Fase 1 (2026-12-10)
### Agregado
- Estructura modular inicial desde cero (`config/`, `src/core/`, `src/interfaces/`, `docs/`, `tests/unit/`).
- Configuración centralizada tipada (`config/settings.py`) con `SecretStr` para credenciales.
- Logs estructurados con `correlation_id` y redacción de secretos (`src/core/logging.py`).
- Jerarquía tipada de errores (`src/core/errors.py`), registro de salud (`src/core/health.py`), bus de eventos acotado por prioridad (`src/core/events.py`) y supervisor con timeouts y cancelación (`src/core/tasks.py`).
- Contratos e interfaces desacopladas (`src/interfaces/`), incluyendo `robotics.py` con `NullRoboticsController` (robótica física pospuesta a Fase 12).
- ADRs 001, 002 y 003 y pruebas unitarias de aislamiento.

