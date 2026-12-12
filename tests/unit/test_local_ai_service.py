from pathlib import Path

from src.ai_local.registry import ExecutionDevice, ModelRuntimeMatrix
from src.ai_local.service import LocalAIService
from src.ai_local.telemetry import SystemTelemetryReader
from src.core.health import HealthState
from src.interfaces.ai import AIRequest, AIResponse


class _FakeLLM:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def active_device(self) -> str:
        return "cpu"

    async def generate(self, request: AIRequest) -> AIResponse:
        if self.should_fail:
            raise RuntimeError("ollama down")
        return AIResponse(text="Hola, todo bien.", model="qwen2.5:1.5b", source="local", latency_ms=120.0)


def test_model_runtime_matrix_reflects_real_devices() -> None:
    matrix = ModelRuntimeMatrix()
    assert matrix.get("retinaface_mobile320").device == ExecutionDevice.NPU  # type: ignore[union-attr]
    assert matrix.get("rkllm").device == ExecutionDevice.UNSUPPORTED  # type: ignore[union-attr]
    assert matrix.get("qwen2.5:1.5b").device == ExecutionDevice.CPU  # type: ignore[union-attr]


def test_telemetry_reader_parses_sys_thermal_and_meminfo(tmp_path: Path) -> None:
    z0 = tmp_path / "thermal_zone0"
    z0.mkdir()
    (z0 / "type").write_text("npu-thermal\n", encoding="utf-8")
    (z0 / "temp").write_text("42500\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        6000000 kB\nMemAvailable:    3200000 kB\n", encoding="utf-8")

    snap = SystemTelemetryReader(thermal_root=tmp_path, meminfo_path=meminfo).read()
    assert snap.npu_temp_c == 42.5
    assert snap.mem_available_mb == 3125.0


async def test_local_ai_fallback_on_error_and_thermal_limit(tmp_path: Path) -> None:
    z0 = tmp_path / "thermal_zone0"
    z0.mkdir()
    (z0 / "type").write_text("soc-thermal\n", encoding="utf-8")
    (z0 / "temp").write_text("38000\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 3000000 kB\n", encoding="utf-8")
    tel = SystemTelemetryReader(thermal_root=tmp_path, meminfo_path=meminfo)

    # Caso 1: OK
    svc_ok = LocalAIService(llm_client=_FakeLLM(should_fail=False), telemetry=tel, thermal_throttle_c=75.0)
    r_ok = await svc_ok.generate_with_fallback(AIRequest(prompt="Hola"))
    assert r_ok.used_fallback is False
    assert svc_ok.health_check().state == HealthState.HEALTHY

    # Caso 2: Error -> fallback determinista
    svc_err = LocalAIService(llm_client=_FakeLLM(should_fail=True), telemetry=tel, thermal_throttle_c=75.0)
    r_err = await svc_err.generate_with_fallback(AIRequest(prompt="Hola"))
    assert r_err.used_fallback is True
    assert svc_err.health_check().state == HealthState.DEGRADED

    # Caso 3: Alerta térmica -> evita carga LLM
    (z0 / "temp").write_text("78000\n", encoding="utf-8")
    r_hot = await svc_ok.generate_with_fallback(AIRequest(prompt="Hola"))
    assert r_hot.used_fallback is True
    assert "thermal" in svc_ok.health_check().detail

