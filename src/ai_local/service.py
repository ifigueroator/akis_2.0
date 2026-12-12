"""Gestor de IA local: selección de modelo, control térmico y política de fallback."""

from typing import AsyncIterator, Optional

from src.core.health import ComponentHealth, HealthState
from src.core.logging import get_logger
from src.interfaces.ai import AIRequest, AIResponse, ILocalAIClient

from .registry import ModelRuntimeMatrix
from .telemetry import SystemTelemetryReader

logger = get_logger("ai_local.service")


class LocalAIService:
    """Coordina inferencia local, protege RAM/temperatura y provee fallback determinista."""

    name = "local_ai"

    def __init__(
        self,
        llm_client: ILocalAIClient,
        matrix: Optional[ModelRuntimeMatrix] = None,
        telemetry: Optional[SystemTelemetryReader] = None,
        thermal_throttle_c: float = 75.0,
    ) -> None:
        self.llm = llm_client
        self.matrix = matrix or ModelRuntimeMatrix()
        self.telemetry = telemetry or SystemTelemetryReader()
        self.thermal_throttle_c = thermal_throttle_c
        self._last_error: str = ""

    def health_check(self) -> ComponentHealth:
        snap = self.telemetry.read()
        if snap.max_temp_c >= self.thermal_throttle_c:
            return ComponentHealth(
                name=self.name,
                state=HealthState.DEGRADED,
                detail=f"thermal_warning ({snap.max_temp_c}C >= {self.thermal_throttle_c}C)",
            )
        if self._last_error:
            return ComponentHealth(
                name=self.name,
                state=HealthState.DEGRADED,
                detail=f"fallback_active ({self._last_error})",
            )
        return ComponentHealth(
            name=self.name,
            state=HealthState.HEALTHY,
            detail=f"device={self.llm.active_device()}, temp={snap.max_temp_c}C",
        )

    async def generate_with_fallback(self, request: AIRequest) -> AIResponse:
        """Ejecuta IA local y aplica fallback determinista ante fallo o alerta térmica."""
        snap = self.telemetry.read()
        if snap.max_temp_c >= self.thermal_throttle_c:
            logger.warning(f"Protección térmica activa ({snap.max_temp_c}C); evitando carga LLM local")
            return AIResponse(
                text="Estoy reduciendo mi carga por temperatura alta. Puedo ayudarte con recordatorios y funciones básicas.",
                model="deterministic-thermal-fallback",
                source="local",
                latency_ms=0.0,
                used_fallback=True,
            )

        try:
            resp = await self.llm.generate(request)
            self._last_error = ""
            return resp
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning(f"Fallback local activado tras fallo LLM: {exc}")
            return AIResponse(
                text="En este momento no puedo procesar una respuesta elaborada localmente, pero sigo atento a tus órdenes básicas.",
                model="deterministic-error-fallback",
                source="local",
                latency_ms=0.0,
                used_fallback=True,
            )

    async def stream_with_fallback(self, request: AIRequest) -> AsyncIterator[str]:
        """Genera tokens en streaming con protección térmica y fallback determinista."""
        snap = self.telemetry.read()
        if snap.max_temp_c >= self.thermal_throttle_c:
            logger.warning(f"Protección térmica activa ({snap.max_temp_c}C); evitando carga LLM local")
            yield "Estoy reduciendo mi carga por temperatura alta. Puedo ayudarte con recordatorios y funciones básicas."
            return

        stream_fn = getattr(self.llm, "generate_stream", None)
        if not callable(stream_fn):
            resp = await self.generate_with_fallback(request)
            if resp.text:
                yield resp.text
            return

        yielded = False
        try:
            async for chunk in stream_fn(request):
                yielded = True
                yield chunk
            self._last_error = ""
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning(f"Fallback local activado tras fallo streaming LLM: {exc}")
            if not yielded:
                yield "En este momento no puedo procesar una respuesta elaborada localmente, pero sigo atento a tus órdenes básicas."

