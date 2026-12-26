import numpy as np
import pytest

from src.biometrics.liveness import PassiveLivenessEvaluator
from src.biometrics.matcher import BiometricMatcher
from src.biometrics.models import EmbeddingSpec, StoredIdentity
from src.core.errors import ContractViolationError
from src.interfaces.biometrics import EmbeddingRecord, FaceDetection, IdentityState


def _unit_vec(seed: int) -> tuple[float, ...]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=128).astype(np.float32)
    v = v / np.linalg.norm(v)
    return tuple(float(x) for x in v)


def test_matcher_separates_known_unknown_spoof_and_authenticated() -> None:
    matcher = BiometricMatcher(cosine_threshold=0.85, l2_threshold=0.55)
    v_alice = _unit_vec(1)
    v_bob = _unit_vec(2)
    gallery = [
        StoredIdentity(person_id="p1", display_name="Alice", embedding=v_alice),
        StoredIdentity(person_id="p2", display_name="Bob", embedding=v_bob, is_active=False),
    ]
    query_alice = EmbeddingRecord(
        vector=v_alice,
        model_id="vladmandic-face-api",
        model_version="1.7.15",
        preprocessing_version="rgb-crop-v1",
        dimension=128,
    )

    assert matcher.identify(query_alice, gallery, quality_ok=False, liveness_verified=True).state == IdentityState.LOW_QUALITY
    assert matcher.identify(query_alice, gallery, quality_ok=True, liveness_verified=False).state == IdentityState.SPOOF_SUSPECTED

    known = matcher.identify(query_alice, gallery, quality_ok=True, liveness_verified=True)
    assert known.state == IdentityState.KNOWN
    assert known.person_id == "p1"

    auth = matcher.verify("p1", query_alice, gallery, quality_ok=True, liveness_verified=True)
    assert auth.state == IdentityState.AUTHENTICATED

    query_inactive = EmbeddingRecord(
        vector=v_bob,
        model_id="vladmandic-face-api",
        model_version="1.7.15",
        preprocessing_version="rgb-crop-v1",
        dimension=128,
    )
    assert matcher.identify(query_inactive, gallery, quality_ok=True, liveness_verified=True).state == IdentityState.UNKNOWN


def test_matcher_rejects_incompatible_model_spec() -> None:
    matcher = BiometricMatcher()
    wrong_model = EmbeddingRecord(
        vector=_unit_vec(9),
        model_id="arcface-r100",
        model_version="1.0.0",
        preprocessing_version="bgr-112",
        dimension=128,
    )
    with pytest.raises(ContractViolationError):
        matcher.identify(wrong_model, [], quality_ok=True, liveness_verified=True)


def test_passive_liveness_detects_static_or_flat_frames() -> None:
    ev = PassiveLivenessEvaluator(min_frame_diff=1.0, min_texture_var=15.0)
    det = FaceDetection(bbox=(20, 20, 100, 100), confidence=0.95)
    rng = np.random.default_rng(7)
    frame1 = rng.integers(50, 210, size=(120, 160, 3), dtype=np.uint8).tobytes()
    assert ev.evaluate_sync(frame1, 160, 120, det) is False  # primer frame todavía no prueba movimiento
    # Frame idéntico congelado -> falla liveness
    assert ev.evaluate_sync(frame1, 160, 120, det) is False

