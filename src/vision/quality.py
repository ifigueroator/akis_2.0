"""Evaluación de calidad facial antes de intentar reconocimiento biométrico."""

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass(frozen=True)
class QualityReport:
    passed: bool
    brightness: float
    sharpness: float
    face_width: int
    face_height: int
    reasons: List[str] = field(default_factory=list)


class FaceQualityAssessor:
    """Evalúa tamaño, encuadre, iluminación y nitidez de un recorte facial RGB."""

    def __init__(
        self,
        min_face_px: int = 64,
        min_brightness: float = 35.0,
        max_brightness: float = 235.0,
        min_sharpness: float = 20.0,
        min_aspect_ratio: float = 0.55,
        max_aspect_ratio: float = 1.6,
    ) -> None:
        self.min_face_px = min_face_px
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_sharpness = min_sharpness
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio

    def assess(
        self,
        rgb_bytes: bytes,
        frame_width: int,
        frame_height: int,
        bbox: Tuple[int, int, int, int],
    ) -> QualityReport:
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame_width, x2)
        y2 = min(frame_height, y2)
        fw = max(0, x2 - x1)
        fh = max(0, y2 - y1)

        reasons: List[str] = []
        if fw < self.min_face_px or fh < self.min_face_px:
            reasons.append("face_too_small")

        if fh > 0:
            ratio = fw / fh
            if ratio < self.min_aspect_ratio or ratio > self.max_aspect_ratio:
                reasons.append("bad_aspect_ratio")

        if fw == 0 or fh == 0:
            return QualityReport(False, 0.0, 0.0, fw, fh, reasons or ["empty_bbox"])

        frame = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((frame_height, frame_width, 3))
        crop = frame[y1:y2, x1:x2]
        gray = (
            0.299 * crop[:, :, 0].astype(np.float32)
            + 0.587 * crop[:, :, 1].astype(np.float32)
            + 0.114 * crop[:, :, 2].astype(np.float32)
        )
        brightness = float(np.mean(gray))
        if brightness < self.min_brightness:
            reasons.append("too_dark")
        elif brightness > self.max_brightness:
            reasons.append("overexposed")

        if gray.shape[0] >= 3 and gray.shape[1] >= 3:
            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)
            sharpness = float(np.var(gx) + np.var(gy))
        else:
            sharpness = 0.0

        if sharpness < self.min_sharpness:
            reasons.append("blurry")

        return QualityReport(
            passed=len(reasons) == 0,
            brightness=round(brightness, 2),
            sharpness=round(sharpness, 2),
            face_width=fw,
            face_height=fh,
            reasons=reasons,
        )

