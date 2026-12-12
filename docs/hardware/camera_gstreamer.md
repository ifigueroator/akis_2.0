# Captura de Vídeo y Cámaras — Fase 2 (Radxa Rock 4D)

## Hardware validado en placa real (`192.168.1.42`)
- **Cámara principal (USB)**: `Logitech Webcam C925e` en `/dev/video20` (formato nativo `YUYV 640x480` a `10/15/30 fps`).
- **Cámara de respaldo (MIPI-CSI / ISP)**: `rkisp_mainpath` en `/dev/video11` (`/dev/video-camera0 -> video11`, `rkcif-mipi-lvds1`).
- **Plugins GStreamer verificados**: `v4l2src`, `videoconvert`, `videoscale`, `videorate`, `jpegdec`, `fdsink`.

## Política de buffers y doble escala
1. El frame principal (`640x480 RGB`) se conserva íntegro para reconocimiento facial (Fase 3).
2. Se genera una copia reducida (`320x320 RGB`) para detección en NPU (`RetinaFace_mobile320.rknn`).
3. `LatestFrameBuffer` mantiene `maxsize=2`: si el consumidor se retrasa, se descarta el frame antiguo y se prioriza siempre el más reciente.
4. Ante desconexión/EOF/timeout, `GStreamerCameraService` limpia el subproceso y reintenta; tras 2 fallos consecutivos cambia automáticamente al dispositivo de respaldo (`/dev/video11`).

