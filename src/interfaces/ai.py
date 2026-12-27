"""Contratos de IA local y remota (Fases 6 y 8)."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple


@dataclass(frozen=True)
class AIRequest:
    prompt: str
    system_prompt: str = ""
    person_id: Optional[str] = None
    correlation_id: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)
    images: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AIResponse:
    text: str
    model: str
    source: str  # "local" | "odonato"
    latency_ms: float = 0.0
    used_fallback: bool = False


class ILocalAIClient(Protocol):
    async def generate(self, request: AIRequest) -> AIResponse: ...
    def active_device(self) -> str: ...  # "npu" | "cpu"


class IRemoteAIClient(Protocol):
    async def generate(self, request: AIRequest) -> AIResponse: ...
    async def embed_text(self, text: str) -> List[float]: ...

