"""Matriz de compatibilidad modelo / runtime / dispositivo en Radxa Rock 4D."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class ExecutionDevice(str, Enum):
    NPU = "npu"
    CPU = "cpu"
    HYBRID_NPU_CPU = "hybrid_npu_cpu"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    task: str  # "vision_detection" | "face_embedding" | "stt" | "tts" | "llm"
    runtime: str
    device: ExecutionDevice
    verified: bool
    notes: str = ""


class ModelRuntimeMatrix:
    """Inventario explícito de modelos y su dispositivo real de ejecución."""

    def __init__(self) -> None:
        self._models: Dict[str, ModelSpec] = {
            "retinaface_mobile320": ModelSpec(
                name="retinaface_mobile320",
                task="vision_detection",
                runtime="rknnlite 2.3.0 / librknnrt 2.3.0",
                device=ExecutionDevice.NPU,
                verified=True,
                notes="NPU_CORE_0 (~4.98 ms medido en Fase 3)",
            ),
            "whisper_tiny_encoder_rknn": ModelSpec(
                name="whisper_tiny_encoder_rknn",
                task="stt",
                runtime="rknnlite 2.3.0 + onnxruntime 1.32.0",
                device=ExecutionDevice.HYBRID_NPU_CPU,
                verified=False,
                notes="Encoder en NPU (.rknn); decoder en CPU (.onnx)",
            ),
            "whisper_base_ggml": ModelSpec(
                name="whisper_base_ggml",
                task="stt",
                runtime="whisper-cli (whisper.cpp)",
                device=ExecutionDevice.CPU,
                verified=True,
                notes="Alta precisión en español (~9.8 s con carga en Fase 5)",
            ),
            "piper_es_ar_daniela": ModelSpec(
                name="piper_es_ar_daniela",
                task="tts",
                runtime="piper + onnxruntime",
                device=ExecutionDevice.CPU,
                verified=True,
                notes="Síntesis local 22050 Hz",
            ),
            "face_api_128d": ModelSpec(
                name="face_api_128d",
                task="face_embedding",
                runtime="Node v18 + tfjs-backend-wasm",
                device=ExecutionDevice.CPU,
                verified=True,
                notes="Compatible con odonato_db (~276 ms por recorte)",
            ),
            "qwen2.5:1.5b": ModelSpec(
                name="qwen2.5:1.5b",
                task="llm",
                runtime="Ollama (ggml Q4_K_M)",
                device=ExecutionDevice.CPU,
                verified=True,
                notes="986 MB; contexto acotado para 6 GB RAM",
            ),
            "rkllm": ModelSpec(
                name="rkllm",
                task="llm",
                runtime="librkllmrt",
                device=ExecutionDevice.UNSUPPORTED,
                verified=False,
                notes="No hay librkllmrt.so ni binario rkllm instalado en el sistema",
            ),
        }

    def get(self, name: str) -> Optional[ModelSpec]:
        return self._models.get(name)

    def register(self, spec: ModelSpec) -> None:
        self._models[spec.name] = spec

    def list_all(self) -> List[ModelSpec]:
        return list(self._models.values())

    def list_by_device(self, device: ExecutionDevice) -> List[ModelSpec]:
        return [m for m in self._models.values() if m.device == device]

