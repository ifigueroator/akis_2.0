from src.biometrics.calibration import evaluate_cosine_calibration


def test_biometric_calibration_computes_far_frr_and_eer() -> None:
    genuine = [0.94, 0.91, 0.89, 0.87, 0.86, 0.83]
    impostor = [0.40, 0.55, 0.62, 0.71, 0.78, 0.81]

    report = evaluate_cosine_calibration(genuine, impostor)
    assert 0.0 <= report.eer <= 0.25
    assert 0.80 <= report.recommended_threshold <= 0.88
    assert len(report.curve) == 8

