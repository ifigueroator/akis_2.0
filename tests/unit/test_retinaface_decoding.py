import numpy as np

from src.vision.anchors import generate_retinaface_priors
from src.vision.retinaface_rknn import decode_retinaface_outputs


def test_retinaface_priors_count_and_bounds() -> None:
    priors = generate_retinaface_priors((320, 320))
    assert priors.shape == (4200, 4)
    assert np.all(priors[:, 0:2] >= 0.0)
    assert np.all(priors[:, 0:2] <= 1.0)


def test_decode_retinaface_outputs_maps_to_original_coords() -> None:
    priors = generate_retinaface_priors((320, 320))
    loc = np.zeros((1, 4200, 4), dtype=np.float32)
    conf = np.zeros((1, 4200, 2), dtype=np.float32)
    conf[:, :, 0] = 0.99
    conf[:, :, 1] = 0.01
    # Activar anchor 1000 con alta confianza
    conf[0, 1000, 0] = 0.02
    conf[0, 1000, 1] = 0.98
    landms = np.zeros((1, 4200, 10), dtype=np.float32)

    dets = decode_retinaface_outputs(
        loc=loc,
        conf=conf,
        landms=landms,
        priors=priors,
        orig_width=640,
        orig_height=480,
        conf_threshold=0.65,
    )
    assert len(dets) == 1
    assert dets[0].confidence >= 0.95
    x1, y1, x2, y2 = dets[0].bbox
    assert 0 <= x1 < x2 <= 640
    assert 0 <= y1 < y2 <= 480
    assert len(dets[0].landmarks) == 5

