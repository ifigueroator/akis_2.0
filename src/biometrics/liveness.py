"""Evaluación de liveness / anti-spoofing pasiva separada del reconocimiento."""

from typing import Optional
import numpy as np

from src.interfaces.biometrics import FaceDetection


class PassiveLivenessEvaluator:
    """Evaluador pasivo inicial (varianza temporal y textura local).

    Detecta cuadros congelados (foto estática perfecta) o baja textura de pantalla.
    No sustituye un desafío activo para operaciones críticas.
    """

    def __init__(
        self,
        min_frame_diff: float = 0.8,
        min_texture_var: float = 18.0,
    ) -> None:
        self.min_frame_diff = min_frame_diff
        self.min_texture_var = min_texture_var
        self._prev_crop: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_crop = None

    def evaluate_sync(
        self,
        rgb_bytes: bytes,
        frame_width: int,
        frame_height: int,
        detection: FaceDetection,
    ) -> bool:
        if frame_width <= 0 or frame_height <= 0 or len(rgb_bytes) != frame_width * frame_height * 3:
            self.reset()
            return False
        x1, y1, x2, y2 = detection.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_width, x2), min(frame_height, y2)
        if x2 <= x1 or y2 <= y1:
            return False

        frame = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((frame_height, frame_width, 3))
        crop = frame[y1:y2, x1:x2].astype(np.float32)
        gray = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]

        if float(np.var(gray)) < self.min_texture_var:
            return False

        # Normalizar a 32x32 para tolerar variaciones de +-px en bbox entre frames reales
        ry = np.linspace(0, gray.shape[0] - 1, 32).astype(np.intp)
        rx = np.linspace(0, gray.shape[1] - 1, 32).astype(np.intp)
        gray_norm = gray[np.ix_(ry, rx)]

        if self._prev_crop is not None and self._prev_crop.shape == gray_norm.shape:
            mean_diff = float(np.mean(np.abs(gray_norm - self._prev_crop)))
            self._prev_crop = gray_norm
            return mean_diff >= self.min_frame_diff

        self._prev_crop = gray_norm
        return False

    async def evaluate(self, frame_bytes: bytes, detection: FaceDetection, width: int = 640, height: int = 480) -> bool:
        return self.evaluate_sync(frame_bytes, width, height, detection)

