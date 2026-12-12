# ADR-003: Robótica física (ESP32-S3 N16R8) pospuesta hasta Fase 12

- **Estado**: Aceptado (Fase 1)
- **Contexto**: El Plan de Desarrollo AKIS 2.0 exige validar primero el sistema inteligente completo (Fases 1–11) antes de incorporar motores, actuadores y navegación física.
- **Decisión**: En las Fases 1–11 solo se definen contratos de movimiento, telemetría y seguridad local (`IRoboticsController`, `IRoboticsSafetyGuard`) y un controlador nulo/simulado (`NullRoboticsController`) en `src/interfaces/robotics.py`. No se instala `pyserial` ni se genera firmware en `firmware/esp32/` hasta la Fase 12.
- **Consecuencias**: Cero acoplamiento con puertos serie, GPIO o hardware de potencia durante el desarrollo del núcleo inteligente; las protecciones críticas y parada segura permanecerán locales.

