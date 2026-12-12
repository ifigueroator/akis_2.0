import ast
from pathlib import Path

from src.interfaces import MotionCommand, NullRoboticsController, SafetyState
from src.main import run_smoke_cycle


async def test_null_robotics_controller_and_smoke_cycle() -> None:
    ctrl = NullRoboticsController()
    assert await ctrl.connect() is True
    assert await ctrl.send_motion(MotionCommand(linear_mps=0.2, max_duration_ms=300)) is True
    await ctrl.emergency_stop("test_stop")
    telem = await ctrl.read_telemetry()
    assert telem.safety_state == SafetyState.EMERGENCY_STOP
    assert telem.emergency_stop_active is True
    assert await ctrl.send_motion(MotionCommand(linear_mps=0.2, max_duration_ms=300)) is False

    health = await run_smoke_cycle()
    assert health["status"] == "healthy"


def test_no_hardware_drivers_or_circular_core_imports() -> None:
    root = Path(__file__).resolve().parents[2]
    # Fase 10 habilita spidev/gpiod únicamente en src/display/; robótica (serial) sigue prohibida hasta Fase 12.
    always_forbidden = {"serial", "cv2"}

    for py_file in (root / "src").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in always_forbidden, f"{py_file} importa {top}"
                    if top == "rknnlite":
                        assert (
                            "src/vision/" in str(py_file) or "src/speech/whisper_rknn_worker.py" in str(py_file)
                        ), f"{py_file} importa rknnlite fuera de src/vision/ o src/speech/whisper_rknn_worker.py"
                    if top in {"spidev", "gpiod"}:
                        assert "src/display/" in str(py_file), f"{py_file} importa {top} fuera de src/display/"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in always_forbidden, f"{py_file} importa {top}"
                if top == "rknnlite":
                    assert (
                        "src/vision/" in str(py_file) or "src/speech/whisper_rknn_worker.py" in str(py_file)
                    ), f"{py_file} importa rknnlite fuera de src/vision/ o src/speech/whisper_rknn_worker.py"
                if top in {"spidev", "gpiod"}:
                    assert "src/display/" in str(py_file), f"{py_file} importa {top} fuera de src/display/"
                if "src/core/" in str(py_file):
                    assert not node.module.startswith("src.interfaces"), (
                        f"Dependencia circular/invertida en {py_file}: {node.module}"
                    )

