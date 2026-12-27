"""Renderizador UI moderno de alto contraste con anillo luminoso para TFT 480x320."""

from pathlib import Path
from typing import Dict, Tuple
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.interfaces.display import GALLERY_BUTTONS, TOUCH_BUTTONS, DisplayMode, DisplayState

# (label, ring_color_left, ring_color_right, glow_tint)
_MODE_THEMES: Dict[DisplayMode, Tuple[str, Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]] = {
    DisplayMode.IDLE: ("EN ESPERA", (56, 189, 248), (99, 102, 241), (16, 48, 72)),
    DisplayMode.LISTENING: ("ESCUCHANDO...", (45, 245, 210), (56, 165, 255), (14, 68, 78)),
    DisplayMode.THINKING: ("PENSANDO...", (129, 140, 248), (56, 189, 248), (28, 38, 86)),
    DisplayMode.SPEAKING: ("HABLANDO", (56, 225, 255), (34, 211, 238), (14, 62, 84)),
    DisplayMode.VISION: ("ANALIZANDO...", (168, 85, 247), (56, 225, 255), (56, 24, 92)),
    DisplayMode.GALLERY: ("FOTOS", (56, 189, 248), (99, 102, 241), (16, 48, 72)),
    DisplayMode.ALERT: ("ATENCIÓN", (248, 113, 113), (251, 146, 60), (88, 22, 24)),
    DisplayMode.OFFLINE: ("MODO LOCAL", (251, 191, 36), (245, 158, 11), (68, 50, 16)),
}


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
        if bold
        else (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    )
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


class AccessibleUIRenderer:
    """Genera frames RGB888 480x320 con estética oscura, anillo luminoso y barra táctil."""

    def __init__(self, width: int = 480, height: int = 320, background_dir: Path = Path("fondo_pantalla")) -> None:
        self.width = width
        self.height = height
        self._font_lg = _load_font(25, bold=True)
        self._font_md = _load_font(16, bold=False)
        self._font_btn = _load_font(15, bold=True)
        self._font_sm = _load_font(14, bold=True)
        self._font_xs = _load_font(13, bold=True)
        self._bases: Dict[DisplayMode, Image.Image] = {
            mode: self._build_base_canvas(mode) for mode in DisplayMode
        }

    def _build_base_canvas(self, mode: DisplayMode) -> Image.Image:
        _, c_left, c_right, glow_tint = _MODE_THEMES[mode]
        base = Image.new("RGB", (self.width, self.height), color=(7, 13, 20))

        # Resplandor radial suave detrás del anillo central
        glow_layer = Image.new("RGB", (self.width, self.height), color=(7, 13, 20))
        gd = ImageDraw.Draw(glow_layer)
        cx, cy = self.width // 2, 92
        gd.ellipse([(cx - 125, cy - 80), (cx + 125, cy + 80)], fill=glow_tint)
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=32))
        base = Image.blend(base, glow_layer, alpha=0.85)

        # Halo del anillo luminoso (pre-renderizado con blur para máxima suavidad)
        ring_halo = Image.new("RGB", (self.width, self.height), color=(0, 0, 0))
        hd = ImageDraw.Draw(ring_halo)
        r = 35
        hd.arc([(cx - r, cy - r), (cx + r, cy + r)], start=90, end=270, fill=c_left, width=7)
        hd.arc([(cx - r, cy - r), (cx + r, cy + r)], start=270, end=90, fill=c_right, width=7)
        ring_halo = ring_halo.filter(ImageFilter.GaussianBlur(radius=7))
        base = Image.composite(
            Image.new("RGB", (self.width, self.height), (255, 255, 255)),
            base,
            Image.new("L", (self.width, self.height), 0),
        )
        # Suma aditiva suave del halo sobre el fondo
        from PIL import ImageChops

        base = ImageChops.lighter(base, ring_halo)

        # Anillo nítido exterior + núcleo interior luminoso
        draw = ImageDraw.Draw(base)
        for i in range(18):
            t = i / 17.0
            col = _lerp_color(c_left, c_right, t)
            a1 = 90 + i * 10
            a2 = a1 + 12
            draw.arc([(cx - r, cy - r), (cx + r, cy + r)], start=a1, end=a2, fill=col, width=4)
            col_r = _lerp_color(c_right, c_left, t)
            b1 = 270 + i * 10
            b2 = b1 + 12
            draw.arc([(cx - r, cy - r), (cx + r, cy + r)], start=b1, end=b2, fill=col_r, width=4)
        draw.ellipse([(cx - r + 2, cy - r + 2), (cx + r - 2, cy + r - 2)], outline=(215, 248, 255), width=1)

        # Barra superior y línea divisoria sutil
        draw.rectangle([(0, 0), (self.width, 40)], fill=(10, 17, 26))
        draw.line([(0, 40), (self.width, 40)], fill=(26, 44, 62), width=1)
        # Punto luminoso cyan junto al título
        draw.ellipse([(14, 15), (24, 25)], fill=(56, 232, 255))
        draw.ellipse([(16, 17), (22, 23)], fill=(205, 250, 255))

        # Contenedor inferior redondeado (dock de controles)
        draw.rounded_rectangle([(12, 250), (self.width - 12, 310)], radius=14, fill=(13, 22, 32), outline=(34, 54, 72), width=1)

        return base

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

    def _draw_speaker_icon(self, draw: ImageDraw.ImageDraw, x: int, y: int, plus: bool) -> None:
        col = (210, 226, 240)
        draw.polygon([(x, y + 4), (x + 4, y + 4), (x + 8, y + 1), (x + 8, y + 13), (x + 4, y + 10), (x, y + 10)], fill=col)
        draw.arc([(x + 7, y + 3), (x + 12, y + 11)], start=-60, end=60, fill=col, width=1)
        if plus:
            draw.arc([(x + 9, y + 1), (x + 15, y + 13)], start=-60, end=60, fill=col, width=1)

    def _draw_power_icon(self, draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
        col = (255, 255, 255)
        draw.arc([(x, y + 1), (x + 12, y + 13)], start=-55, end=235, fill=col, width=2)
        draw.line([(x + 6, y), (x + 6, y + 6)], fill=col, width=2)

    def _draw_bt_icon(self, draw: ImageDraw.ImageDraw, x: int, y: int, col: Tuple[int, int, int]) -> None:
        draw.line([(x + 3, y), (x + 3, y + 12)], fill=col, width=1)
        draw.line([(x + 3, y), (x + 7, y + 3), (x, y + 9)], fill=col, width=1)
        draw.line([(x + 3, y + 12), (x + 7, y + 9), (x, y + 3)], fill=col, width=1)

    def _draw_wifi_bars(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        signal: int,
        connected: bool,
    ) -> None:
        bars = 0
        if connected:
            if signal >= 75:
                bars = 4
            elif signal >= 50:
                bars = 3
            elif signal >= 25:
                bars = 2
            elif signal > 0:
                bars = 1
        heights = (4, 7, 10, 13)
        base_y = y + 13
        for idx, h in enumerate(heights):
            bx = x + idx * 4
            active = connected and (idx < bars)
            col = (85, 228, 250) if active else ((120, 65, 65) if not connected else (45, 70, 88))
            draw.rectangle([(bx, base_y - h), (bx + 2, base_y)], fill=col)

    def _draw_thumb_icon(self, draw: ImageDraw.ImageDraw, cx: int, cy: int, up: bool, col: Tuple[int, int, int]) -> None:
        if up:
            # Puño + pulgar arriba
            draw.rounded_rectangle([(cx - 9, cy - 2), (cx + 8, cy + 11)], radius=3, fill=col)
            draw.rounded_rectangle([(cx - 3, cy - 13), (cx + 4, cy)], radius=2, fill=col)
            draw.rectangle([(cx - 14, cy - 1), (cx - 10, cy + 11)], fill=col)
        else:
            # Puño + pulgar abajo
            draw.rounded_rectangle([(cx - 9, cy - 11), (cx + 8, cy + 2)], radius=3, fill=col)
            draw.rounded_rectangle([(cx - 3, cy), (cx + 4, cy + 13)], radius=2, fill=col)
            draw.rectangle([(cx - 14, cy - 11), (cx - 10, cy + 1)], fill=col)

    def _render_gallery(self, state: DisplayState) -> bytes:
        img = Image.new("RGB", (self.width, self.height), color=(8, 14, 22))
        draw = ImageDraw.Draw(img)
        draw.rectangle([(0, 0), (self.width, 38)], fill=(12, 20, 30))
        counter = f"FOTOS GUARDADAS ({state.gallery_index + 1}/{state.gallery_total})" if state.gallery_total > 0 else "SIN FOTOS GUARDADAS"
        draw.text((16, 10), counter, fill=(226, 242, 255), font=self._font_btn)

        if state.gallery_image_path and Path(state.gallery_image_path).exists():
            try:
                pic = Image.open(state.gallery_image_path).convert("RGB")
                pic.thumbnail((460, 208), Image.Resampling.BILINEAR)
                px = (self.width - pic.width) // 2
                py = 42 + (208 - pic.height) // 2
                img.paste(pic, (px, py))
            except Exception:
                self._draw_centered_text(draw, (20, 80, self.width - 20, 210), "Error al abrir imagen", self._font_md, (248, 113, 113))
        else:
            self._draw_centered_text(draw, (20, 80, self.width - 20, 210), "No hay imágenes capturadas aún", self._font_md, (148, 163, 184))

        draw.rectangle([(0, 250), (self.width, self.height)], fill=(12, 20, 30))
        for btn in GALLERY_BUTTONS:
            if btn.id == "gallery_delete":
                fill, outline = (140, 34, 42), (248, 113, 113)
            elif btn.id == "gallery_close":
                fill, outline = (20, 74, 96), (56, 225, 255)
            else:
                fill, outline = (24, 38, 52), (68, 96, 124)
            draw.rounded_rectangle([(btn.x1, btn.y1), (btn.x2, btn.y2)], radius=9, fill=fill, outline=outline, width=1)
            self._draw_centered_text(draw, (btn.x1, btn.y1, btn.x2, btn.y2), btn.label, self._font_btn, (255, 255, 255))
        return img.tobytes()

    def render_rgb888(self, state: DisplayState) -> bytes:
        if state.mode == DisplayMode.GALLERY:
            return self._render_gallery(state)
        mode_label = _MODE_THEMES.get(state.mode, (state.mode.value.upper(),))[0]
        img = self._bases.get(state.mode, self._bases[DisplayMode.IDLE]).copy()
        draw = ImageDraw.Draw(img)

        # Título superior
        draw.text((20, 11), state.title[:10], fill=(242, 248, 252), font=self._font_btn)

        # Pastilla Wi-Fi con barras de señal + SSID
        if state.wifi_connected:
            wifi_text = (state.wifi_ssid or "Wi-Fi")[:12]
            draw.rounded_rectangle([(104, 8), (236, 32)], radius=12, fill=(11, 36, 46), outline=(42, 138, 158), width=1)
            self._draw_wifi_bars(draw, 113, 13, state.wifi_signal, True)
            draw.text((133, 12), wifi_text, fill=(148, 238, 252), font=self._font_xs)
        else:
            draw.rounded_rectangle([(104, 8), (236, 32)], radius=12, fill=(44, 22, 22), outline=(170, 82, 72), width=1)
            self._draw_wifi_bars(draw, 113, 13, 0, False)
            draw.text((133, 12), "WiFi: Off", fill=(255, 185, 155), font=self._font_xs)

        # Identificador de quién responde (IA: RADXA vs IA: ODONATO)
        if state.response_source in ("odonato", "delegated_async"):
            draw.rounded_rectangle([(242, 8), (340, 32)], radius=12, fill=(38, 28, 72), outline=(129, 140, 248), width=1)
            self._draw_centered_text(draw, (242, 8, 340, 32), "IA: ODONATO", self._font_xs, (199, 210, 254))
        elif state.response_source == "local":
            draw.rounded_rectangle([(242, 8), (340, 32)], radius=12, fill=(14, 48, 42), outline=(52, 211, 153), width=1)
            self._draw_centered_text(draw, (242, 8, 340, 32), "IA: RADXA", self._font_xs, (167, 243, 208))

        # Pastilla Bluetooth en esquina superior derecha
        if state.bt_speaker_connected:
            bt_text = f"BT: {state.bt_speaker_name[:10]}" if state.bt_speaker_name else "BT: ON"
            draw.rounded_rectangle([(346, 8), (466, 32)], radius=12, fill=(11, 36, 46), outline=(42, 138, 158), width=1)
            self._draw_bt_icon(draw, 357, 14, (85, 228, 250))
            draw.text((370, 12), bt_text, fill=(148, 238, 252), font=self._font_xs)
        elif state.bt_speaker_name:
            draw.rounded_rectangle([(346, 8), (466, 32)], radius=12, fill=(44, 22, 22), outline=(170, 82, 72), width=1)
            self._draw_bt_icon(draw, 357, 14, (255, 160, 130))
            draw.text((370, 12), "BT: Off", fill=(255, 185, 155), font=self._font_xs)

        # Estado principal centrado bajo el anillo
        self._draw_centered_text(draw, (20, 138, self.width - 20, 168), mode_label, self._font_lg, (255, 255, 255))

        # Saludo centrado
        if state.user_label:
            self._draw_centered_text(
                draw,
                (20, 171, self.width - 20, 193),
                f"Hola, {state.user_label[:24]}",
                self._font_md,
                (208, 224, 238),
            )

        # Pastilla de consultas pendientes en Odonato (si hay)
        if state.pending_queries > 0:
            draw.rounded_rectangle([(112, 48), (274, 74)], radius=10, fill=(145, 86, 16), outline=(255, 210, 110), width=1)
            draw.text((122, 53), f"Odonato: {state.pending_queries} en curso", fill=(255, 255, 255), font=self._font_xs)

        # Pastilla central de subtítulo (con ícono de ondas)
        if state.subtitle:
            pill_box = (82, 200, 398, 234)
            draw.rounded_rectangle(pill_box, radius=17, fill=(18, 30, 42), outline=(46, 78, 100), width=1)
            # Ícono de ondas a la izquierda de la pastilla
            wx = 102
            for idx, h in enumerate((4, 8, 12, 7, 5)):
                bx = wx + idx * 4
                draw.line([(bx, 217 - h // 2), (bx, 217 + h // 2)], fill=(72, 220, 248), width=2)
            self._draw_centered_text(draw, (124, 202, 388, 232), state.subtitle[:32], self._font_md, (226, 238, 248))

        # Botones táctiles (dedo arriba/abajo laterales + barra inferior)
        for btn in TOUCH_BUTTONS:
            if btn.id == "photos":
                draw.rounded_rectangle([(btn.x1, btn.y1), (btn.x2, btn.y2)], radius=10, fill=(20, 34, 48), outline=(72, 130, 175), width=1)
                self._draw_centered_text(draw, (btn.x1, btn.y1, btn.x2, btn.y2), btn.label, self._font_xs, (190, 232, 255))
            elif btn.id == "proactive_toggle":
                if state.proactive_enabled:
                    fill = (14, 62, 56)
                    outline = (45, 212, 191)
                    txt_col = (153, 246, 228)
                    label = "PROACTIVO: ON"
                else:
                    fill = (22, 30, 40)
                    outline = (68, 86, 108)
                    txt_col = (148, 163, 184)
                    label = "PROACTIVO: OFF"
                draw.rounded_rectangle([(btn.x1, btn.y1), (btn.x2, btn.y2)], radius=10, fill=fill, outline=outline, width=1)
                self._draw_centered_text(draw, (btn.x1, btn.y1, btn.x2, btn.y2), label, self._font_xs, txt_col)
            elif btn.id == "thumb_up":
                active = state.feedback_state == "up"
                fill = (16, 130, 82) if active else (16, 44, 34)
                outline = (110, 245, 185) if active else (52, 211, 153)
                draw.rounded_rectangle([(btn.x1, btn.y1), (btn.x2, btn.y2)], radius=12, fill=fill, outline=outline, width=2 if active else 1)
                self._draw_thumb_icon(draw, (btn.x1 + btn.x2) // 2, btn.y1 + 24, up=True, col=(230, 255, 245))
                self._draw_centered_text(draw, (btn.x1, btn.y2 - 18, btn.x2, btn.y2 - 2), btn.label, self._font_xs, (180, 248, 215))
            elif btn.id == "thumb_down":
                active = state.feedback_state == "down"
                fill = (165, 38, 48) if active else (50, 20, 26)
                outline = (255, 145, 155) if active else (248, 113, 113)
                draw.rounded_rectangle([(btn.x1, btn.y1), (btn.x2, btn.y2)], radius=12, fill=fill, outline=outline, width=2 if active else 1)
                self._draw_thumb_icon(draw, (btn.x1 + btn.x2) // 2, btn.y1 + 24, up=False, col=(255, 230, 235))
                self._draw_centered_text(draw, (btn.x1, btn.y2 - 18, btn.x2, btn.y2 - 2), btn.label, self._font_xs, (254, 202, 202))
            elif btn.id == "power":
                fill = (210, 95, 15) if state.shutdown_confirm else (188, 52, 52)
                outline = (255, 220, 120) if state.shutdown_confirm else (228, 96, 96)
                label = "CONFIRMAR" if state.shutdown_confirm else btn.label
                draw.rounded_rectangle([(btn.x1, btn.y1), (btn.x2, btn.y2)], radius=9, fill=fill, outline=outline, width=1)
                self._draw_power_icon(draw, btn.x1 + 14, btn.y1 + 13)
                self._draw_centered_text(draw, (btn.x1 + 24, btn.y1, btn.x2 - 4, btn.y2), label, self._font_btn, (255, 255, 255))
            else:
                draw.rounded_rectangle(
                    [(btn.x1, btn.y1), (btn.x2, btn.y2)],
                    radius=9,
                    fill=(24, 38, 52),
                    outline=(54, 78, 100),
                    width=1,
                )
                self._draw_speaker_icon(draw, btn.x1 + 12, btn.y1 + 13, plus=(btn.id == "vol_up"))
                self._draw_centered_text(
                    draw,
                    (btn.x1 + 22, btn.y1, btn.x2 - 4, btn.y2),
                    btn.label,
                    self._font_btn,
                    (236, 244, 252),
                )

        # Barra de progreso de volumen + porcentaje entre - VOL y + VOL
        vol = max(0, min(100, state.volume_percent))
        # Barra izquierda (progreso cyan) + texto % + pista derecha
        bar_y1, bar_y2 = 277, 283
        track_x1, track_x2 = 114, 146
        draw.rounded_rectangle([(track_x1, bar_y1), (track_x2, bar_y2)], radius=3, fill=(32, 48, 64))
        fill_w = max(4, int((track_x2 - track_x1) * (vol / 100.0)))
        draw.rounded_rectangle([(track_x1, bar_y1), (track_x1 + fill_w, bar_y2)], radius=3, fill=(56, 226, 255))
        self._draw_centered_text(draw, (148, 260, 188, 300), f"{vol}%", self._font_sm, (80, 228, 255))
        draw.rounded_rectangle([(190, bar_y1), (206, bar_y2)], radius=3, fill=(32, 48, 64))

        if state.remote_in_use:
            draw.rounded_rectangle(
                [(56, 88), (424, 232)],
                radius=16,
                fill=(12, 24, 38),
                outline=(245, 180, 50),
                width=3,
            )
            self._draw_centered_text(draw, (64, 106, 416, 144), "EN USO REMOTO", self._font_lg, (255, 220, 120))
            self._draw_centered_text(
                draw,
                (64, 150, 416, 180),
                "Controlado desde Tablet",
                self._font_sm,
                (148, 238, 252),
            )
            if state.user_label:
                self._draw_centered_text(
                    draw,
                    (64, 186, 416, 214),
                    f"Usuario: {state.user_label[:22]}",
                    self._font_xs,
                    (208, 224, 238),
                )

        return img.tobytes()
