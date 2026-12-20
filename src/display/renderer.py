"""Renderizador UI accesible (alto contraste y tipografía legible) para 480x320."""

from pathlib import Path
from typing import Dict, Optional, Tuple
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from src.interfaces.display import DisplayMode, DisplayState

_MODE_COLORS: Dict[DisplayMode, Tuple[Tuple[int, int, int], str]] = {
    DisplayMode.IDLE: ((20, 32, 48), "EN ESPERA"),
    DisplayMode.LISTENING: ((16, 85, 65), "ESCUCHANDO..."),
    DisplayMode.THINKING: ((45, 55, 110), "PENSANDO..."),
    DisplayMode.SPEAKING: ((24, 90, 130), "HABLANDO"),
    DisplayMode.ALERT: ((155, 30, 30), "ATENCIÓN"),
    DisplayMode.OFFLINE: ((75, 65, 35), "MODO LOCAL"),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_background(bg_dir: Path, width: int, height: int) -> Optional[Image.Image]:
    if not bg_dir.exists():
        return None
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files = sorted(bg_dir.glob(ext))
        if files:
            try:
                img = Image.open(files[0]).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
                return ImageEnhance.Brightness(img).enhance(0.55)
            except Exception:
                return None
    return None


class AccessibleUIRenderer:
    """Genera frames RGB888 480x320 de alto contraste para adultos mayores."""

    def __init__(self, width: int = 480, height: int = 320, background_dir: Path = Path("fondo_pantalla")) -> None:
        self.width = width
        self.height = height
        self._font_lg = _load_font(34)
        self._font_md = _load_font(22)
        self._font_sm = _load_font(16)
        self._bg_image = _load_background(background_dir, width, height)

    def render_rgb888(self, state: DisplayState) -> bytes:
        bg_color, mode_label = _MODE_COLORS.get(state.mode, ((20, 32, 48), state.mode.value.upper()))
        if self._bg_image is not None and state.mode == DisplayMode.IDLE:
            img = self._bg_image.copy()
        else:
            img = Image.new("RGB", (self.width, self.height), color=bg_color)
        draw = ImageDraw.Draw(img)

        # Barra superior limpia (título + estado de parlante Bluetooth si aplica)
        draw.rectangle([(0, 0), (self.width, 46)], fill=(12, 18, 26))
        draw.text((16, 12), state.title[:20], fill=(245, 248, 250), font=self._font_sm)
        if state.bt_speaker_connected:
            bt_label = f"BT: {state.bt_speaker_name[:12]}" if state.bt_speaker_name else "BT: Conectado"
            draw.ellipse([(278, 15), (290, 27)], fill=(95, 235, 155))
            draw.text((298, 12), bt_label, fill=(110, 235, 160), font=self._font_sm)
        elif state.bt_speaker_name:
            draw.ellipse([(278, 15), (290, 27)], fill=(235, 120, 95))
            draw.text((298, 12), "BT: Desconectado", fill=(255, 175, 95), font=self._font_sm)

        # Estado principal grande
        draw.text((24, 82), mode_label, fill=(255, 255, 255), font=self._font_lg)

        # Usuario reconocido (solo etiqueta segura)
        if state.user_label:
            draw.text((24, 146), f"Hola, {state.user_label[:24]}", fill=(215, 238, 255), font=self._font_md)

        # Marcador visible de preguntas en búsqueda en Odonato
        if state.pending_queries > 0:
            badge_text = f"En curso sin resp: {state.pending_queries}"
            draw.rectangle([(235, 140), (self.width - 18, 182)], fill=(185, 115, 20), outline=(255, 225, 130), width=2)
            draw.text((246, 148), badge_text, fill=(255, 255, 255), font=self._font_sm)

        # Subtítulo / recordatorio / alerta legible
        if state.subtitle:
            draw.rectangle([(18, 200), (self.width - 18, 296)], fill=(15, 22, 32), outline=(180, 200, 220), width=2)
            draw.text((30, 222), state.subtitle[:42], fill=(255, 255, 255), font=self._font_md)

        return img.tobytes()

