# Sistema de Audio y Voz — Fase 5 (Radxa Rock 4D)

## Dispositivos ALSA verificados en placa (`192.168.1.42`)
- **Captura por defecto**: `plughw:0,0` (`Logitech Webcam C925e` USB Audio) a `16000 Hz`, `S16_LE`, mono.
- **Reproducción por defecto**: `plughw:2,0` (`rockchip-es8388` / `ES8323 HiFi-0`), salida HDMI opcional en `plughw:1,0`.

## Motores locales
- **VAD y Turnos**: `EnergyVAD` (RMS en NumPy) + `VoiceTurnManager` con detección de silencio (`1.0 s`) y **barge-in** (3 frames consecutivos de voz durante `SPEAKING` cancelan inmediatamente el TTS).
- **STT**: `/usr/local/bin/whisper-cli` con `ggml-base.bin` / `ggml-tiny.bin` (`-l es -nt -np`).
- **TTS**: `piper` con `es_AR-daniela-high.onnx` (`22050 Hz` leído desde `.onnx.json`) canalizado a `aplay`.

