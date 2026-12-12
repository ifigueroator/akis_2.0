"""Detector facial RetinaFace Mobile320 en NPU RK3576 (rknnlite)."""

from pathlib import Path
import time
from typing import Any, List, Optional, Tuple
import numpy as np

from src.core.logging import get_logger
from src.interfaces.biometrics import FaceDetection

from .anchors import decode_boxes, decode_landmarks, generate_retinaface_priors, nms_boxes

logger = get_logger("vision.retinaface")


def decode_retinaface_outputs(
    loc: np.ndarray,
    conf: np.ndarray,
    landms: np.ndarray,
    priors: np.ndarray,
    orig_width: int,
    orig_height: int,
    conf_threshold: float = 0.65,
    nms_threshold: float = 0.4,
) -> List[FaceDetection]:
    """Decodifica tensores (4200, 4), (4200, 2), (4200, 10) a FaceDetection en coordenadas originales."""
    loc_2d = np.squeeze(loc, axis=0) if loc.ndim == 3 else loc
    conf_2d = np.squeeze(conf, axis=0) if conf.ndim == 3 else conf
    landms_2d = np.squeeze(landms, axis=0) if landms.ndim == 3 else landms

    # Si los logits de confianza no suman ~1, aplicar softmax
    if conf_2d.shape[-1] == 2:
        row_sums = conf_2d.sum(axis=-1)
        if not np.allclose(row_sums, 1.0, atol=1e-2):
            exp = np.exp(conf_2d - np.max(conf_2d, axis=-1, keepdims=True))
            conf_2d = exp / np.sum(exp, axis=-1, keepdims=True)
        scores = conf_2d[:, 1]
    else:
        scores = conf_2d.reshape(-1)

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    boxes = decode_boxes(loc_2d[mask], priors[mask])
    pts = decode_landmarks(landms_2d[mask], priors[mask])
    filt_scores = scores[mask]

    keep = nms_boxes(boxes, filt_scores, iou_threshold=nms_threshold)
    detections: List[FaceDetection] = []
    for idx in keep:
        x1 = int(np.clip(round(float(boxes[idx, 0]) * orig_width), 0, orig_width - 1))
        y1 = int(np.clip(round(float(boxes[idx, 1]) * orig_height), 0, orig_height - 1))
        x2 = int(np.clip(round(float(boxes[idx, 2]) * orig_width), 0, orig_width))
        y2 = int(np.clip(round(float(boxes[idx, 3]) * orig_height), 0, orig_height))
        if x2 <= x1 or y2 <= y1:
            continue
        lm = tuple(
            (
                round(float(pts[idx, p * 2]) * orig_width, 1),
                round(float(pts[idx, p * 2 + 1]) * orig_height, 1),
            )
            for p in range(5)
        )
        detections.append(
            FaceDetection(
                bbox=(x1, y1, x2, y2),
                confidence=round(float(filt_scores[idx]), 4),
                landmarks=lm,
            )
        )
    return detections


class RetinaFaceRKNNDetector:
    """Wrapper NPU para RetinaFace_mobile320.rknn (320x320 RGB NHWC)."""

    def __init__(
        self,
        model_path: Path | str = Path("models/RetinaFace_mobile320.rknn"),
        conf_threshold: float = 0.65,
        nms_threshold: float = 0.4,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self._priors = generate_retinaface_priors((320, 320))
        self._rknn: Any = None
        self.last_inference_ms: float = 0.0

    @property
    def is_ready(self) -> bool:
        return self._rknn is not None

    def load(self) -> bool:
        if not self.model_path.exists():
            logger.warning(f"Modelo RetinaFace RKNN no encontrado: {self.model_path}")
            return False
        try:
            from rknnlite.api import RKNNLite  # type: ignore

            rknn = RKNNLite()
            if rknn.load_rknn(str(self.model_path)) != 0:
                logger.error(f"Error cargando RKNN: {self.model_path}")
                return False
            if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
                rknn.release()
                logger.error("Error inicializando runtime NPU_CORE_0")
                return False
            self._rknn = rknn
            logger.info(f"RetinaFace RKNN cargado en NPU_CORE_0: {self.model_path}")
            return True
        except Exception as exc:
            logger.warning(f"rknnlite no disponible ({exc})")
            return False

    def detect(
        self,
        rgb_320_bytes: bytes,
        orig_width: int = 640,
        orig_height: int = 480,
    ) -> List[FaceDetection]:
        """Ejecuta detección facial en NPU sobre copia RGB 320x320."""
        if self._rknn is None:
            return []
        expected = 320 * 320 * 3
        if len(rgb_320_bytes) != expected:
            raise ValueError(f"Entrada NPU debe ser RGB 320x320 ({expected} bytes)")

        arr = np.frombuffer(rgb_320_bytes, dtype=np.uint8).reshape((1, 320, 320, 3))
        t0 = time.perf_counter()
        outputs = self._rknn.inference(inputs=[arr])
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not outputs or len(outputs) < 3:
            return []

        return decode_retinaface_outputs(
            loc=outputs[0],
            conf=outputs[1],
            landms=outputs[2],
            priors=self._priors,
            orig_width=orig_width,
            orig_height=orig_height,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )

    def close(self) -> None:
        if self._rknn is not None:
            self._rknn.release()
            self._rknn = None

