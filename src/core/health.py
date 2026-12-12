"""Registro de estado de salud (health checks) desacoplado por componente."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Awaitable, Callable, Dict, Optional


class HealthState(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass(frozen=True)
class ComponentHealth:
    name: str
    state: HealthState
    detail: str = ""
    checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


HealthCheckFn = Callable[[], ComponentHealth | Awaitable[ComponentHealth]]


class HealthRegistry:
    """Agrega chequeos de salud de módulos independientes sin acoplarlos entre sí."""

    def __init__(self, check_timeout_s: float = 2.0) -> None:
        self._checks: Dict[str, HealthCheckFn] = {}
        self._check_timeout_s = check_timeout_s

    def register(self, name: str, check_fn: HealthCheckFn) -> None:
        self._checks[name] = check_fn

    def unregister(self, name: str) -> None:
        self._checks.pop(name, None)

    async def evaluate_one(self, name: str) -> Optional[ComponentHealth]:
        fn = self._checks.get(name)
        if fn is None:
            return None
        try:
            result = fn()
            if asyncio.iscoroutine(result) or isinstance(result, Awaitable):
                return await asyncio.wait_for(result, timeout=self._check_timeout_s)
            return result
        except asyncio.TimeoutError:
            return ComponentHealth(name=name, state=HealthState.UNHEALTHY, detail="health check timeout")
        except Exception as exc:
            return ComponentHealth(name=name, state=HealthState.UNHEALTHY, detail=str(exc))

    async def evaluate_all(self) -> Dict[str, object]:
        results: Dict[str, ComponentHealth] = {}
        for name in list(self._checks.keys()):
            res = await self.evaluate_one(name)
            if res is not None:
                results[name] = res

        overall = HealthState.HEALTHY
        for item in results.values():
            if item.state == HealthState.UNHEALTHY:
                overall = HealthState.UNHEALTHY
                break
            if item.state == HealthState.DEGRADED:
                overall = HealthState.DEGRADED

        return {
            "status": overall.value,
            "components": {
                k: {"state": v.state.value, "detail": v.detail, "checked_at": v.checked_at.isoformat()}
                for k, v in results.items()
            },
        }

