"""Construcción acotada del prompt personalizado sin revelar datos de otros usuarios."""

from datetime import datetime
from typing import Callable, Optional

from src.interfaces.odonato import CognitiveContext

from .fast_path import format_current_date_es


class ContextBuilder:
    """Construye un system prompt compacto (compatible con LLM local y Odonato)."""

    def __init__(self, now_fn: Optional[Callable[[], datetime]] = None) -> None:
        self._now_fn = now_fn or datetime.now

    def build_system_prompt(self, ctx: CognitiveContext, *, user_name: str = "Usuario") -> str:
        now = self._now_fn()
        now_line = f"Fecha y hora actual del sistema: {format_current_date_es(now)}, {now.strftime('%H:%M')}."
        if ctx.person_id == "guest":
            return (
                "Eres AKIS, un robot asistente amable y claro para acompañamiento de adultos mayores. "
                f"{now_line} "
                "Responde por voz en 1 o 2 frases muy cortas (máximo 30 palabras), sin rodeos. "
                "Estás interactuando con un invitado sin perfil privado cargado. "
                "No reveles información personal de ningún usuario."
            )

        parts = [
            f"Eres AKIS, robot asistente cercano para {user_name}.",
            now_line,
            f"Tono preferido: {ctx.preferred_tone}. Nivel de detalle: {ctx.verbosity_level}/3.",
            "Responde por voz en 1 o 2 frases muy cortas (máximo 30 palabras), sin relleno.",
            "No realices diagnósticos médicos ni modifiques tratamientos o dosis.",
        ]
        if ctx.bio_summary:
            parts.append(f"Resumen: {ctx.bio_summary[:160]}")
        if ctx.facts:
            parts.append("Datos conocidos: " + "; ".join(ctx.facts[:3])[:260])
        if ctx.negative_guidelines:
            parts.append("Restricciones a respetar: " + "; ".join(ctx.negative_guidelines[:3])[:220])
        if ctx.memories:
            parts.append("Recuerdos relevantes: " + " | ".join(m[:160] for m in ctx.memories[:3]))
        prompt = "\n".join(parts)
        return prompt[:1600]

