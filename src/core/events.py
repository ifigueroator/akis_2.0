"""Bus de eventos interno con cola acotada, prioridades y aislamiento de handlers."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, IntEnum
import itertools
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import uuid4

from .errors import QueueFullError
from .logging import get_logger

logger = get_logger("core.events")


class EventPriority(IntEnum):
    """Prioridad de despacho (menor valor = mayor prioridad)."""

    CRITICAL = 0  # Seguridad física / parada / alertas críticas
    HIGH = 1      # Voz activa / interrupción de usuario
    NORMAL = 2    # Percepción / biometría / eventos ordinarios
    LOW = 3       # Telemetría / sincronización en segundo plano


class BackpressurePolicy(str, Enum):
    REJECT = "reject"
    DROP_LOWEST_ON_FULL = "drop_lowest_on_full"


@dataclass(frozen=True)
class Event:
    topic: str
    payload: Dict[str, Any] = field(default_factory=dict)
    priority: EventPriority = EventPriority.NORMAL
    correlation_id: str = field(default_factory=lambda: uuid4().hex[:12])
    event_id: str = field(default_factory=lambda: uuid4().hex)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


EventHandler = Callable[[Event], Awaitable[None] | None]


class BoundedEventBus:
    """Bus asíncrono con PriorityQueue acotada para evitar fugas de memoria."""

    def __init__(
        self,
        maxsize: int = 256,
        policy: BackpressurePolicy = BackpressurePolicy.REJECT,
        handler_timeout_s: float = 5.0,
    ) -> None:
        if maxsize < 1:
            raise ValueError("maxsize debe ser >= 1")
        self._maxsize = maxsize
        self._policy = policy
        self._handler_timeout_s = handler_timeout_s
        self._queue: asyncio.PriorityQueue[tuple[int, int, Event]] = asyncio.PriorityQueue(maxsize=maxsize)
        self._seq = itertools.count()
        self._subscribers: Dict[str, List[EventHandler]] = {}
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._dropped_count = 0

    @property
    def qsize(self) -> int:
        return self._queue.qsize()

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        self._subscribers.setdefault(topic, []).append(handler)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        handlers = self._subscribers.get(topic, [])
        if handler in handlers:
            handlers.remove(handler)

    async def publish(self, event: Event) -> None:
        """Publica un evento respetando el límite maxsize de la cola."""
        item = (int(event.priority), next(self._seq), event)
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            if self._policy == BackpressurePolicy.REJECT:
                raise QueueFullError(f"Cola EventBus llena (maxsize={self._maxsize}) para topic '{event.topic}'") from exc
            self._drop_one_low_priority_or_fail(item)

    def _drop_one_low_priority_or_fail(self, incoming: tuple[int, int, Event]) -> None:
        # Inspección segura dentro del loop: descarta el elemento de menor prioridad (mayor valor)
        internal = self._queue._queue  # type: ignore[attr-defined]
        if not internal:
            raise QueueFullError("Cola EventBus vacía inesperadamente durante backpressure")
        worst_idx = max(range(len(internal)), key=lambda i: (internal[i][0], -internal[i][1]))
        if internal[worst_idx][0] < incoming[0]:
            self._dropped_count += 1
            raise QueueFullError(
                f"Evento de prioridad {incoming[2].priority.name} rechazado por cola saturada con mayor prioridad"
            )
        internal.pop(worst_idx)
        self._queue.task_done()  # Equilibra el put del evento descartado.
        import heapq
        heapq.heapify(internal)
        self._dropped_count += 1
        self._queue.put_nowait(incoming)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._dispatch_loop(), name="akis-event-bus")

    async def stop(self, drain_timeout_s: float = 2.0) -> None:
        self._running = False
        if self._worker_task is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=drain_timeout_s)
        except asyncio.TimeoutError:
            logger.warning("Timeout drenando EventBus; cancelando worker.")
        self._worker_task.cancel()
        try:
            await self._worker_task
        except asyncio.CancelledError:
            pass
        self._worker_task = None

    async def _dispatch_loop(self) -> None:
        while self._running or not self._queue.empty():
            try:
                _, _, event = await asyncio.wait_for(self._queue.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            try:
                await self._dispatch_event(event)
            finally:
                self._queue.task_done()

    async def _dispatch_event(self, event: Event) -> None:
        handlers = list(self._subscribers.get(event.topic, []))
        for handler in handlers:
            try:
                res = handler(event)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    await asyncio.wait_for(res, timeout=self._handler_timeout_s)
            except asyncio.TimeoutError:
                logger.error(f"Timeout en handler de '{event.topic}' (event_id={event.event_id})")
            except Exception as exc:
                logger.error(f"Error en handler de '{event.topic}': {exc}")

