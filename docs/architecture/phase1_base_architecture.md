# Arquitectura Base — Fase 1 (AKIS 2.0)

## Principio de límites y dirección de dependencias

```text
src/main.py
  ├── config/settings.py
  ├── src/core/          (errors, logging, health, events, tasks)
  └── src/interfaces/    (contratos puros: camera, biometrics, audio, ai, odonato, display, robotics)
```

- **Sin dependencias circulares**: `src/core/` no importa `src/interfaces/` ni módulos de dominio; `src/interfaces/` solo depende de tipos estándar (`dataclasses`, `typing`, `enum`, `abc`) y `src/core/errors.py` si aplica.
- **Aislamiento de hardware**: ningún módulo de Fase 1 importa `rknnlite`, `serial`, `spidev`, `gpiod` ni `cv2`.
- **Concurrencia controlada**: `EventBus` usa una cola con `maxsize` acotado y prioridades (`CRITICAL` > `HIGH` > `NORMAL` > `LOW`), evitando crecimiento ilimitado en memoria (6 GB RAM en Radxa Rock 4D).

