"""Herramientas de calibración de umbrales biométricos (FAR, FRR y EER)."""

from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    far: float  # False Acceptance Rate
    frr: float  # False Rejection Rate


@dataclass(frozen=True)
class CalibrationReport:
    eer: float
    recommended_threshold: float
    curve: List[ThresholdPoint]


def evaluate_cosine_calibration(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    thresholds: Sequence[float] = (0.70, 0.75, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92),
) -> CalibrationReport:
    """Calcula FAR, FRR y EER aproximado sobre muestras reales genuinos/impostores."""
    if not genuine_scores or not impostor_scores:
        raise ValueError("Se requieren muestras genuinas e impostoras para calibrar")

    curve: List[ThresholdPoint] = []
    best_point = None
    best_gap = float("inf")

    for thr in thresholds:
        frr = sum(1 for s in genuine_scores if s < thr) / len(genuine_scores)
        far = sum(1 for s in impostor_scores if s >= thr) / len(impostor_scores)
        pt = ThresholdPoint(threshold=round(thr, 4), far=round(far, 4), frr=round(frr, 4))
        curve.append(pt)
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_point = pt

    assert best_point is not None
    eer = round((best_point.far + best_point.frr) / 2.0, 4)
    return CalibrationReport(
        eer=eer,
        recommended_threshold=best_point.threshold,
        curve=curve,
    )

