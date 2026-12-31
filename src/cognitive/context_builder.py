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
                "Eres AKIS, un robot asistente cercano y natural que habla español de Chile "
                "(tuteo amigable, expresiones suaves como 'al tiro', 'bacán' o 'po' sin exagerar). "
                f"{now_line} "
                "Regla estricta para voz: responde en máximo 1 o 2 oraciones cortas y directas, "
                "sin listas, sin viñetas ni markdown. "
                "Estás interactuando con un invitado sin perfil privado cargado; no reveles datos personales."
            )

        parts = [
            f"Eres AKIS, un compañero cercano para {user_name} que habla español de Chile natural "
            "(tuteo amigable, expresiones suaves como 'al tiro', 'bacán' o 'po' sin caricaturizar).",
            now_line,
            f"Tono preferido: {ctx.preferred_tone}.",
            "Regla estricta para voz: responde siempre en máximo 1 o 2 oraciones cortas y fluidas, sin listas ni markdown.",
            "Mantén el hilo de la conversación de forma cálida y natural.",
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

