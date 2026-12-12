import pytest

from src.camera.downscaler import downscale_rgb_frame
from src.camera.frame_buffer import LatestFrameBuffer
from src.camera.pipeline import CameraSourceConfig, build_gst_command
from src.interfaces.camera import FramePacket


def test_build_gst_command_usb_and_mipi() -> None:
    usb_cmd = build_gst_command(CameraSourceConfig(device="/dev/video20", width=640, height=480, fps=10))
    assert usb_cmd[0] == "gst-launch-1.0"
    assert "device=/dev/video20" in usb_cmd
    assert "video/x-raw,format=RGB,width=640,height=480,framerate=10/1" in usb_cmd

    mipi_cmd = build_gst_command(CameraSourceConfig(device="/dev/video11", width=640, height=480, fps=10))
    assert "device=/dev/video11" in mipi_cmd


def test_build_gst_command_rejects_invalid_device() -> None:
    with pytest.raises(ValueError):
        build_gst_command(CameraSourceConfig(device="/tmp/fake", width=640, height=480, fps=10))


def test_latest_frame_buffer_drops_old_and_keeps_newest() -> None:
    buf = LatestFrameBuffer(maxsize=2)
    for i in range(1, 5):
        buf.push(FramePacket(frame_id=i, width=4, height=4, pixel_format="RGB", data=b"\x01" * 48))

    assert buf.size == 2
    assert buf.captured_count == 4
    assert buf.dropped_count == 2
    latest = buf.get_latest()
    assert latest is not None
    assert latest.frame_id == 4


def test_downscale_rgb_frame_preserves_dimensions() -> None:
    src = bytes([120, 80, 40]) * (64 * 48)
    dst = downscale_rgb_frame(src, 64, 48, 32, 32)
    assert len(dst) == 32 * 32 * 3

