"""Renderizador UI accesible (alto contraste y tipografía legible) para 480x320."""

from pathlib import Path
from typing import Dict, Optional, Tuple
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from src.interfaces.display import TOUCH_BUTTONS, DisplayMode, DisplayState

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

    def _draw_centered_text(
        self,
        draw: ImageDraw.ImageDraw,
        box: Tuple[int, int, int, int],
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        fill: Tuple[int, int, int],
    ) -> None:
        x1, y1, x2, y2 = box
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = x1 + max(0, (x2 - x1 - tw) // 2) - bbox[0]
        ty = y1 + max(0, (y2 - y1 - th) // 2) - bbox[1]
        draw.text((tx, ty), text, fill=fill, font=font)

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
        draw.text((20, 56), mode_label, fill=(255, 255, 255), font=self._font_lg)

        # Usuario reconocido (solo etiqueta segura)
        if state.user_label:
            draw.text((20, 112), f"Hola, {state.user_label[:24]}", fill=(215, 238, 255), font=self._font_md)

        # Marcador visible de preguntas en búsqueda en Odonato
        if state.pending_queries > 0:
            badge_text = f"En curso sin resp: {state.pending_queries}"
            draw.rectangle([(235, 106), (self.width - 14, 144)], fill=(185, 115, 20), outline=(255, 225, 130), width=2)
            draw.text((246, 114), badge_text, fill=(255, 255, 255), font=self._font_sm)

        # Subtítulo / recordatorio / alerta legible
        if state.subtitle:
            draw.rectangle([(14, 156), (self.width - 14, 240)], fill=(15, 22, 32), outline=(180, 200, 220), width=2)
            draw.text((26, 184), state.subtitle[:42], fill=(255, 255, 255), font=self._font_md)

        # Barra inferior táctil: volumen (- / % / +) y botón de apagado
        draw.rectangle([(0, 248), (self.width, self.height)], fill=(12, 18, 26))
        for btn in TOUCH_BUTTONS:
            if btn.id == "power":
                fill = (210, 95, 15) if state.shutdown_confirm else (165, 35, 35)
                outline = (255, 225, 130) if state.shutdown_confirm else (255, 150, 150)
                label = "¿CONFIRMAR?" if state.shutdown_confirm else btn.label
                font = self._font_sm if state.shutdown_confirm else self._font_md
            else:
                fill = (34, 58, 86)
                outline = (140, 185, 230)
                label = btn.label
                font = self._font_md
            draw.rectangle([(btn.x1, btn.y1), (btn.x2, btn.y2)], fill=fill, outline=outline, width=2)
            self._draw_centered_text(draw, (btn.x1, btn.y1, btn.x2, btn.y2), label, font, (255, 255, 255))

        # Indicador numérico del volumen actual entre - VOL y + VOL
        draw.rectangle([(114, 254), (190, 310)], fill=(20, 30, 44), outline=(95, 125, 160), width=1)
        self._draw_centered_text(draw, (114, 254, 190, 310), f"{state.volume_percent}%", self._font_md, (230, 245, 255))

        return img.tobytes()
