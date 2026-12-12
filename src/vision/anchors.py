"""Generación de anchors, decodificación y NMS para RetinaFace Mobile320 (4200 anchors)."""

from typing import List, Sequence, Tuple
import numpy as np


def generate_retinaface_priors(
    image_size: Tuple[int, int] = (320, 320),
    min_sizes: Sequence[Sequence[int]] = ((16, 32), (64, 128), (256, 512)),
    steps: Sequence[int] = (8, 16, 32),
) -> np.ndarray:
    """Genera matriz (N, 4) [cx, cy, w, h] normalizada en [0, 1] para RetinaFace 320x320 (N=4200)."""
    img_h, img_w = image_size
    anchors: List[List[float]] = []
    for k, step in enumerate(steps):
        fm_h = int(np.ceil(img_h / step))
        fm_w = int(np.ceil(img_w / step))
        for i in range(fm_h):
            for j in range(fm_w):
                cx = (j + 0.5) * step / img_w
                cy = (i + 0.5) * step / img_h
                for min_size in min_sizes[k]:
                    s_kx = min_size / img_w
                    s_ky = min_size / img_h
                    anchors.append([cx, cy, s_kx, s_ky])
    return np.asarray(anchors, dtype=np.float32)


def decode_boxes(loc: np.ndarray, priors: np.ndarray, variances: Tuple[float, float] = (0.1, 0.2)) -> np.ndarray:
    """Decodifica offsets (N, 4) a cajas [x1, y1, x2, y2] normalizadas."""
    cx = priors[:, 0] + loc[:, 0] * variances[0] * priors[:, 2]
    cy = priors[:, 1] + loc[:, 1] * variances[0] * priors[:, 3]
    w = priors[:, 2] * np.exp(np.clip(loc[:, 2] * variances[1], -10.0, 10.0))
    h = priors[:, 3] * np.exp(np.clip(loc[:, 3] * variances[1], -10.0, 10.0))
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return np.stack([x1, y1, x2, y2], axis=-1)


def decode_landmarks(
    landms: np.ndarray,
    priors: np.ndarray,
    variances: Tuple[float, float] = (0.1, 0.2),
) -> np.ndarray:
    """Decodifica 5 landmarks faciales (N, 10) normalizados."""
    pts = []
    for idx in range(5):
        px = priors[:, 0] + landms[:, idx * 2] * variances[0] * priors[:, 2]
        py = priors[:, 1] + landms[:, idx * 2 + 1] * variances[0] * priors[:, 3]
        pts.extend([px, py])
    return np.stack(pts, axis=-1)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.4) -> List[int]:
    """Non-Maximum Suppression puro en NumPy sobre cajas [x1, y1, x2, y2]."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep

