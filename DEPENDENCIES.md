# Registro de Dependencias — AKIS 2.0

Cada fase incorpora únicamente las dependencias estrictamente necesarias, verificadas para Python >=3.11 y compatibilidad ARM64 (`aarch64` en Radxa Rock 4D, Debian 12 Bookworm).

## Fase 1 — Arquitectura base e infraestructura

| Paquete | Versión | Justificación | Compatibilidad ARM64 |
| :--- | :--- | :--- | :--- |
| `pydantic` | `>=2.7.0,<3.0.0` | Validación tipada de configuración, eventos y contratos | Sí (wheels `manylinux_aarch64`) |
| `pydantic-settings` | `>=2.2.0,<3.0.0` | Carga centralizada de `.env` y separación de `SecretStr` | Sí (Python puro) |
| `python-dotenv` | `>=1.0.1,<2.0.0` | Lectura segura de archivos `.env` en desarrollo | Sí (Python puro) |
| `pytest` | `>=8.0.0,<9.0.0` | Suite de pruebas unitarias e integración | Sí (desarrollo/CI) |
| `pytest-asyncio` | `>=0.24.0,<1.0.0` | Pruebas de `EventBus`, timeouts, cancelación y supervisión | Sí (desarrollo/CI) |

## Fase 2 — Captura de vídeo y percepción visual

| Paquete | Versión | Justificación | Compatibilidad ARM64 |
| :--- | :--- | :--- | :--- |
| `pillow` | `>=10.4.0,<12.0.0` | Generación de copia reducida RGB (`320x320`) para NPU | Sí (wheels `manylinux_aarch64`) |
| `gst-launch-1.0` (sistema) | `1.22.x` (Bookworm) | Captura GStreamer `v4l2src` sin dependencias Python C | Verificado en Radxa (`OK`) |

## Fase 3 — Detección facial y reconocimiento biométrico con NPU

| Paquete | Versión | Justificación | Compatibilidad ARM64 |
| :--- | :--- | :--- | :--- |
| `numpy` | `>=1.26.0,<3.0.0` | Decodificación de anchors RetinaFace, NMS, calidad y métrica vectorial | Sí (wheels `manylinux_aarch64`; `2.4.6` en Radxa) |
| `rknnlite` (sistema/Radxa) | `2.3.0` | Inferencia NPU `RetinaFace_mobile320.rknn` (`librknnrt 2.3.0`) | Verificado en Radxa (`NPU_CORE_0`) |
| `@vladmandic/face-api` (Node/WASM) | `1.7.15` | Extracción de descriptores 128D compatibles con `odonato_db` | Verificado en Radxa (`models/face_api`) |

## Fase 4 — Integración biométrica con Odonato

| Paquete | Versión | Justificación | Compatibilidad ARM64 |
| :--- | :--- | :--- | :--- |
| `aiosqlite` | `>=0.20.0,<1.0.0` | Caché local reconstruible `akis_cache.db` y cola Outbox | Sí (Python puro; `0.22.1` en Radxa) |
| `asyncpg` | `>=0.29.0,<1.0.0` | Lectura segura de `odonato_db` sin modificar su esquema | Sí (wheels `manylinux_aarch64`; `0.32.0` en Radxa) |
| `httpx` | `>=0.27.0,<1.0.0` | Cliente HTTP asíncrono para `/api/auth/biometric/match` y health | Sí (Python puro) |

## Fase 5 — Sistema de audio y voz

| Paquete / Binario | Versión | Justificación | Compatibilidad ARM64 |
| :--- | :--- | :--- | :--- |
| `whisper-cli` (sistema) | `/usr/local/bin/whisper-cli` | STT local en español (`ggml-tiny.bin` / `ggml-base.bin`) | Verificado en Radxa (`aarch64`) |
| `piper` (TTS) | `/home/radxa/robot/.venv/bin/piper` | Síntesis de voz local (`es_AR-daniela-high.onnx`) | Verificado en Radxa (`aarch64`) |
| `arecord` / `aplay` (ALSA) | Sistema Bookworm | Captura (`plughw:0,0`) y reproducción (`plughw:2,0`) sin bloqueo | Verificado en Radxa (`aarch64`) |

## Fase 10 — Interfaz y pantalla TFT ILI9488

| Paquete | Versión | Justificación | Compatibilidad ARM64 |
| :--- | :--- | :--- | :--- |
| `spidev` | `>=3.6,<4.0` (`aarch64`) | Bus SPI `/dev/spidev1.0` hacia pantalla TFT ILI9488 | Sí (`3.8` en Radxa) |
| `gpiod` | `>=2.2.0,<3.0` (`aarch64`) | Líneas GPIO DC/RST de la pantalla TFT sin X11 | Sí (`2.6.0` en Radxa) |

