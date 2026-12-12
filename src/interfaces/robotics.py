"""Contratos de robótica física y seguridad local (implementación pospuesta a Fase 12).

En Fases 1-11 únicamente existen estas interfaces y NullRoboticsController.
Ningún controlador físico (ESP32-S3 N16R8, UART, CAN, motores) se implementa antes de Fase 12.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Protocol


class SafetyState(str, Enum):
    SAFE_IDLE = "safe_idle"
    MOVING_LIMITED = "moving_limited"
    EMERGENCY_STOP = "emergency_stop"
    LINK_LOST = "link_lost"


@dataclass(frozen=True)
class MotionCommand:
    linear_mps: float = 0.0
    angular_rps: float = 0.0
    max_duration_ms: int = 500
    require_obstacle_clear: bool = True


@dataclass(frozen=True)
class TelemetrySnapshot:
    safety_state: SafetyState = SafetyState.SAFE_IDLE
    obstacle_detected: bool = False
    emergency_stop_active: bool = False
    battery_mv: int = 0
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class IRoboticsSafetyGuard(Protocol):
    def validate_motion(self, cmd: MotionCommand, telemetry: TelemetrySnapshot) -> bool: ...
    def trigger_emergency_stop(self, reason: str) -> None: ...


class IRoboticsController(Protocol):
    async def connect(self) -> bool: ...
    async def disconnect(self) -> None: ...
    async def send_motion(self, cmd: MotionCommand) -> bool: ...
    async def emergency_stop(self, reason: str) -> None: ...
    async def read_telemetry(self) -> TelemetrySnapshot: ...


class NullRoboticsController:
    """Implementación nula/simulada para Fases 1-11 (sin hardware físico)."""

    def __init__(self) -> None:
        self._connected = False
        self._safety_state = SafetyState.SAFE_IDLE

    async def connect(self) -> bool:
        self._connected = True
        return True

    async def disconnect(self) -> None:
        self._connected = False

    async def send_motion(self, cmd: MotionCommand) -> bool:
        if self._safety_state == SafetyState.EMERGENCY_STOP:
            return False
        return self._connected and cmd.max_duration_ms > 0

    async def emergency_stop(self, reason: str) -> None:
        self._safety_state = SafetyState.EMERGENCY_STOP

    async def read_telemetry(self) -> TelemetrySnapshot:
        return TelemetrySnapshot(
            safety_state=self._safety_state,
            emergency_stop_active=(self._safety_state == SafetyState.EMERGENCY_STOP),
        )

