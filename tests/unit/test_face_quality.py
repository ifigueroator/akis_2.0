import numpy as np

from src.vision.quality import FaceQualityAssessor


def test_face_quality_rejects_small_dark_and_blurry() -> None:
    assessor = FaceQualityAssessor(min_face_px=64, min_brightness=35.0, min_sharpness=20.0)
    dark_frame = np.zeros((240, 320, 3), dtype=np.uint8).tobytes()

    small_report = assessor.assess(dark_frame, 320, 240, (10, 10, 40, 40))
    assert small_report.passed is False
    assert "face_too_small" in small_report.reasons
    assert "too_dark" in small_report.reasons
    assert "blurry" in small_report.reasons


def test_face_quality_accepts_sharp_lit_face() -> None:
    assessor = FaceQualityAssessor(min_face_px=64, min_brightness=35.0, min_sharpness=20.0)
    rng = np.random.default_rng(42)
    frame = rng.integers(60, 200, size=(240, 320, 3), dtype=np.uint8).tobytes()

    report = assessor.assess(frame, 320, 240, (50, 50, 150, 170))
    assert report.passed is True
    assert report.reasons == []

