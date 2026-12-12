# Matriz Modelo / Runtime / Dispositivo — Fase 6 (Radxa Rock 4D)

| Modelo / Componente | Tarea | Runtime | Dispositivo | Estado real |
| :--- | :--- | :--- | :--- | :--- |
| `RetinaFace_mobile320.rknn` | Detección facial | `rknnlite 2.3.0` / `librknnrt 2.3.0` | **NPU** (`NPU_CORE_0`) | Validado (`4.98 ms` promedio) |
| `whisper_rknn/encoder.rknn` | STT (encoder) | `rknnlite 2.3.0` + `onnxruntime 1.32.0` | **Híbrido NPU/CPU** | Evaluado en Fase 6 |
| `whisper-cli` (`ggml-base.bin`) | STT español | `whisper.cpp` (ARM64 NEON) | **CPU** | Validado en Fase 5 |
| `piper` (`es_AR-daniela-high.onnx`) | TTS español | `onnxruntime` | **CPU** | Validado en Fase 5 |
| `@vladmandic/face-api` | Embedding 128D | Node `v18.20.4` + TFJS WASM | **CPU** | Validado (`~276 ms`) |
| `qwen2.5:1.5b` (`Q4_K_M`, 986 MB) | LLM local | Ollama (`ggml`) | **CPU** | Validado en Fase 6 |
| `RKLLM` | LLM NPU | `librkllmrt` | **No soportado** | Sin `librkllmrt.so` ni binario en placa |

## Política de concurrencia y fallback
- Concurrencia LLM local limitada a `1` (`asyncio.Semaphore(1)`), `num_ctx=4096` para proteger los `5.8 GiB` de RAM.
- Protección térmica: si `max_temp_c >= 75.0 °C`, se activa respuesta determinista sin cargar el LLM.
- Si Ollama local falla o excede `15.0 s`, `LocalAIService` responde con *fallback* determinista sin bloquear el sistema.

