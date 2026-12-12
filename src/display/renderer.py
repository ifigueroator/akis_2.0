"""Renderizador UI accesible (alto contraste y tipografía legible) para 480x320."""

from pathlib import Path
from typing import Dict, Tuple
from PIL import Image, ImageDraw, ImageFont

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


class AccessibleUIRenderer:
    """Genera frames RGB888 480x320 de alto contraste para adultos mayores."""

    def __init__(self, width: int = 480, height: int = 320) -> None:
        self.width = width
        self.height = height
        self._font_lg = _load_font(34)
        self._font_md = _load_font(22)
        self._font_sm = _load_font(16)

    def render_rgb888(self, state: DisplayState) -> bytes:
        bg_color, mode_label = _MODE_COLORS.get(state.mode, ((20, 32, 48), state.mode.value.upper()))
        img = Image.new("RGB", (self.width, self.height), color=bg_color)
        draw = ImageDraw.Draw(img)

        # Barra superior de conectividad (sin datos privados)
        draw.rectangle([(0, 0), (self.width, 46)], fill=(12, 18, 26))
        net_text = "Odonato: En línea" if state.odonato_online else "Odonato: Local"
        net_color = (110, 235, 150) if state.odonato_online else (255, 205, 95)
        draw.text((16, 12), state.title[:20], fill=(245, 248, 250), font=self._font_sm)
        draw.text((290, 12), net_text, fill=net_color, font=self._font_sm)

        # Estado principal grande
        draw.text((24, 82), mode_label, fill=(255, 255, 255), font=self._font_lg)

        # Usuario reconocido (solo etiqueta segura)
        if state.user_label:
            draw.text((24, 146), f"Hola, {state.user_label[:24]}", fill=(215, 238, 255), font=self._font_md)

        # Marcador visible de preguntas en búsqueda en Odonato
        if state.pending_queries > 0:
            badge_text = f"En búsqueda: {state.pending_queries}"
            draw.rectangle([(255, 140), (self.width - 18, 182)], fill=(185, 115, 20), outline=(255, 225, 130), width=2)
            draw.text((268, 148), badge_text, fill=(255, 255, 255), font=self._font_sm)

        # Subtítulo / recordatorio / alerta legible
        if state.subtitle:
            draw.rectangle([(18, 200), (self.width - 18, 296)], fill=(15, 22, 32), outline=(180, 200, 220), width=2)
            draw.text((30, 222), state.subtitle[:42], fill=(255, 255, 255), font=self._font_md)

        return img.tobytes()

