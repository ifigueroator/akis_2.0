import asyncio
import pytest

from src.core.errors import QueueFullError
from src.core.events import BackpressurePolicy, BoundedEventBus, Event, EventPriority


async def test_event_bus_priority_order() -> None:
    bus = BoundedEventBus(maxsize=10)
    seen: list[str] = []

    async def handler(ev: Event) -> None:
        seen.append(ev.topic)

    bus.subscribe("low", handler)
    bus.subscribe("critical", handler)
    bus.subscribe("normal", handler)

    await bus.publish(Event(topic="low", priority=EventPriority.LOW))
    await bus.publish(Event(topic="normal", priority=EventPriority.NORMAL))
    await bus.publish(Event(topic="critical", priority=EventPriority.CRITICAL))

    await bus.start()
    await bus.stop(drain_timeout_s=1.0)

    assert seen == ["critical", "normal", "low"]


async def test_event_bus_rejects_when_full() -> None:
    bus = BoundedEventBus(maxsize=2, policy=BackpressurePolicy.REJECT)
    await bus.publish(Event(topic="a"))
    await bus.publish(Event(topic="b"))
    with pytest.raises(QueueFullError):
        await bus.publish(Event(topic="c"))


async def test_event_bus_drops_lowest_priority_when_configured() -> None:
    bus = BoundedEventBus(maxsize=2, policy=BackpressurePolicy.DROP_LOWEST_ON_FULL)
    seen: list[str] = []

    async def handler(ev: Event) -> None:
        seen.append(ev.topic)

    bus.subscribe("low", handler)
    bus.subscribe("critical", handler)

    await bus.publish(Event(topic="low", priority=EventPriority.LOW))
    await bus.publish(Event(topic="low", priority=EventPriority.LOW))
    await bus.publish(Event(topic="critical", priority=EventPriority.CRITICAL))

    assert bus.dropped_count == 1
    await bus.start()
    await bus.stop(drain_timeout_s=1.0)
    assert seen[0] == "critical"
    assert len(seen) == 2

