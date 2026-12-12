"""Benchmark de detección facial NPU (RetinaFace_mobile320.rknn) en Radxa Rock 4D."""

from pathlib import Path
import time

import numpy as np
import pytest

from src.vision.retinaface_rknn import RetinaFaceRKNNDetector

MODEL_PATH = Path("/home/radxa/robot/models/RetinaFace_mobile320.rknn")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requiere Radxa con RetinaFace_mobile320.rknn")
def test_radxa_npu_retinaface_latency() -> None:
    det = RetinaFaceRKNNDetector(model_path=MODEL_PATH, conf_threshold=0.65)
    assert det.load() is True, "No se pudo cargar RetinaFace en NPU_CORE_0"
    try:
        dummy_rgb = np.zeros((320, 320, 3), dtype=np.uint8).tobytes()
        latencies: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            det.detect(dummy_rgb, orig_width=640, orig_height=480)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        avg_ms = sum(latencies) / len(latencies)
        print(f"NPU_RETINAFACE_AVG_MS: {avg_ms:.2f} (last_infer={det.last_inference_ms:.2f} ms)")
        assert avg_ms < 100.0
    finally:
        det.close()

