"""Escalado eficiente de frames RGB para entrada NPU (320x320) sin alterar el original."""

from PIL import Image


def downscale_rgb_frame(
    rgb_bytes: bytes,
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> bytes:
    """Genera una copia RGB reducida preservando el frame original de alta calidad."""
    expected = src_width * src_height * 3
    if len(rgb_bytes) != expected:
        raise ValueError(f"Tamaño de frame inválido: {len(rgb_bytes)} != {expected}")
    img = Image.frombytes("RGB", (src_width, src_height), rgb_bytes)
    resized = img.resize((dst_width, dst_height), Image.Resampling.BILINEAR)
    return resized.tobytes()

