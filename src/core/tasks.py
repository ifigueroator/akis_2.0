"""Control de timeouts, cancelación cooperativa y supervisión de servicios."""

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Dict, Optional, Protocol, TypeVar

from .errors import CancelledOperationError, OperationTimeoutError
from .logging import get_logger

logger = get_logger("core.tasks")

T = TypeVar("T")


class CancellationToken:
    """Token cooperativo para cancelar tareas en curso (ej. interrupción de voz)."""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reason: Optional[str] = None

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> Optional[str]:
        return self._reason

    def cancel(self, reason: str = "cancelled") -> None:
        self._reason = reason
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise CancelledOperationError(self._reason or "Operación cancelada")

    async def wait_cancelled(self) -> None:
        await self._event.wait()


async def run_with_timeout(
    coro: Awaitable[T],
    *,
    timeout_s: float,
    operation_name: str = "operation",
    token: Optional[CancellationToken] = None,
) -> T:
    """Ejecuta una corrutina con timeout obligatorio y soporte de CancellationToken."""
    if token is not None and token.is_cancelled:
        task = asyncio.ensure_future(coro)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        token.raise_if_cancelled()

    task = asyncio.ensure_future(coro)
    if token is None:
        try:
            return await asyncio.wait_for(task, timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise OperationTimeoutError(
                f"Timeout ({timeout_s}s) en '{operation_name}'", timeout_s=timeout_s
            ) from exc

    cancel_waiter = asyncio.create_task(token.wait_cancelled())
    try:
        done, pending = await asyncio.wait(
            {task, cancel_waiter},
            timeout=timeout_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for p in pending:
            p.cancel()
        if cancel_waiter in done:
            raise CancelledOperationError(token.reason or f"'{operation_name}' cancelada")
        if task in done:
            return task.result()
        raise OperationTimeoutError(
            f"Timeout ({timeout_s}s) en '{operation_name}'", timeout_s=timeout_s
        )
    finally:
        for t in (task, cancel_waiter):
            if not t.done():
                t.cancel()
        await asyncio.gather(task, cancel_waiter, return_exceptions=True)


class ManagedService(Protocol):
    """Contrato mínimo de un servicio supervisado por AKIS."""

    name: str

    async def start(self) -> None: ...
    async def stop(self) -> None: ...


@dataclass
class ServiceRecord:
    service: ManagedService
    running: bool = False
    restarts: int = 0
    last_error: Optional[str] = None


class ServiceSupervisor:
    """Supervisa el ciclo de vida de servicios independientes con cierre ordenado."""

    def __init__(self, startup_timeout_s: float = 10.0, shutdown_timeout_s: float = 5.0) -> None:
        self._startup_timeout_s = startup_timeout_s
        self._shutdown_timeout_s = shutdown_timeout_s
        self._services: Dict[str, ServiceRecord] = {}
        self._order: list[str] = []

    def register(self, service: ManagedService) -> None:
        if service.name in self._services:
            raise ValueError(f"Servicio duplicado: {service.name}")
        self._services[service.name] = ServiceRecord(service=service)
        self._order.append(service.name)

    async def start_all(self) -> None:
        for name in self._order:
            rec = self._services[name]
            try:
                await run_with_timeout(
                    rec.service.start(),
                    timeout_s=self._startup_timeout_s,
                    operation_name=f"start:{name}",
                )
                rec.running = True
                rec.last_error = None
            except BaseException as exc:
                rec.last_error = type(exc).__name__
                rec.running = True  # Puede haber iniciado parcialmente.
                await self.stop_all()
                raise

    async def restart_service(self, name: str) -> None:
        rec = self._services[name]
        try:
            await run_with_timeout(
                rec.service.stop(),
                timeout_s=self._shutdown_timeout_s,
                operation_name=f"stop:{name}",
            )
        except Exception as exc:
            logger.warning(f"Error deteniendo '{name}' durante reinicio: {exc}")
        await run_with_timeout(
            rec.service.start(),
            timeout_s=self._startup_timeout_s,
            operation_name=f"restart:{name}",
        )
        rec.running = True
        rec.restarts += 1
        rec.last_error = None

    async def stop_all(self) -> None:
        for name in reversed(self._order):
            rec = self._services[name]
            if not rec.running:
                continue
            try:
                await run_with_timeout(
                    rec.service.stop(),
                    timeout_s=self._shutdown_timeout_s,
                    operation_name=f"stop:{name}",
                )
            except Exception as exc:
                rec.last_error = str(exc)
                logger.error(f"Error al detener servicio '{name}': {exc}")
            finally:
                rec.running = False

    def status_snapshot(self) -> Dict[str, Dict[str, object]]:
        return {
            name: {
                "running": rec.running,
                "restarts": rec.restarts,
                "last_error": rec.last_error,
            }
            for name, rec in self._services.items()
        }

