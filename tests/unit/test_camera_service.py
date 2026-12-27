import asyncio

from src.camera.service import GStreamerCameraService
from src.core.health import HealthState


class _FakeStdout:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)

    async def readexactly(self, n: int) -> bytes:
        if not self._chunks:
            if getattr(self, "stay_connected", False):
                await asyncio.Future()
            raise asyncio.IncompleteReadError(partial=b"", expected=n)
        chunk = self._chunks.pop(0)
        if len(chunk) < n:
            raise asyncio.IncompleteReadError(partial=chunk, expected=n)
        return chunk[:n]


class _FakeProc:
    def __init__(self, chunks: list[bytes]) -> None:
        self.stdout = _FakeStdout(chunks)
        self.returncode = None

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return 0 if self.returncode is None else self.returncode


async def test_camera_service_captures_and_recovers_on_disconnect() -> None:
    frame_bytes = b"\x20" * (160 * 120 * 3)
    spawn_calls: list[str] = []

    svc = GStreamerCameraService(
        primary_device="/dev/video20",
        fallback_device="/dev/video11",
        width=160,
        height=120,
        fps=10,
        npu_size=80,
        buffer_maxsize=2,
        reconnect_delay_s=0.05,
        read_timeout_s=1.0,
    )

    async def fake_spawn(device: str):
        spawn_calls.append(device)
        if len(spawn_calls) == 1:
            # 1 frame then EOF (simula desconexión)
            return _FakeProc([frame_bytes])
        proc = _FakeProc([frame_bytes, frame_bytes])
        proc.stdout.stay_connected = True
        return proc

    svc._spawn_pipeline = fake_spawn  # type: ignore[method-assign]

    await svc.start()
    await asyncio.sleep(0.25)

    latest = await svc.get_latest_frame()
    metrics = svc.metrics()
    health = svc.health_check()
    await svc.stop()

    assert latest is not None
    assert len(latest.data) == 160 * 120 * 3
    assert len(latest.npu_data) == 80 * 80 * 3
    assert metrics["frames_captured"] >= 2
    assert metrics["reconnect_count"] >= 1
    assert health.state in (HealthState.HEALTHY, HealthState.DEGRADED)

