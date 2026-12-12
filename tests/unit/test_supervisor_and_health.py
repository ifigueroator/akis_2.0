import asyncio
import pytest

from src.core.errors import CancelledOperationError, OperationTimeoutError
from src.core.health import ComponentHealth, HealthRegistry, HealthState
from src.core.tasks import CancellationToken, ServiceSupervisor, run_with_timeout


class DummyService:
    def __init__(self, name: str) -> None:
        self.name = name
        self.events: list[str] = []

    async def start(self) -> None:
        self.events.append("start")

    async def stop(self) -> None:
        self.events.append("stop")


async def test_run_with_timeout_and_cancellation() -> None:
    async def slow() -> str:
        await asyncio.sleep(2.0)
        return "ok"

    with pytest.raises(OperationTimeoutError):
        await run_with_timeout(slow(), timeout_s=0.05, operation_name="slow_test")

    token = CancellationToken()
    token.cancel("user_interrupted")
    coro = slow()
    try:
        with pytest.raises(CancelledOperationError):
            await run_with_timeout(coro, timeout_s=1.0, operation_name="cancel_test", token=token)
    finally:
        coro.close()


async def test_supervisor_lifecycle_and_health_registry() -> None:
    sup = ServiceSupervisor()
    svc_a = DummyService("a")
    svc_b = DummyService("b")
    sup.register(svc_a)
    sup.register(svc_b)

    await sup.start_all()
    assert sup.status_snapshot()["a"]["running"] is True
    await sup.restart_service("a")
    assert sup.status_snapshot()["a"]["restarts"] == 1
    await sup.stop_all()
    assert sup.status_snapshot()["b"]["running"] is False

    reg = HealthRegistry()
    reg.register("ok", lambda: ComponentHealth(name="ok", state=HealthState.HEALTHY))
    reg.register("warn", lambda: ComponentHealth(name="warn", state=HealthState.DEGRADED, detail="offline"))
    report = await reg.evaluate_all()
    assert report["status"] == "degraded"

