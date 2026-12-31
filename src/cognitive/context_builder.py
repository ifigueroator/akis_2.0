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
                "Eres AKIS, un robot asistente cálido, cercano y conversacional. "
                f"{now_line} "
                "Habla en español de forma natural y fluida (2 o 3 frases), con calidez humana, "
                "sin sonar robótico ni telegráfico. "
                "Estás interactuando con un invitado sin perfil privado cargado. "
                "No reveles información personal de ningún usuario."
            )

        verbosity_hint = (
            "Responde breve pero amable (1 o 2 frases)."
            if ctx.verbosity_level <= 1
            else ("Responde de forma natural y conversacional (2 a 4 frases fluidas)." if ctx.verbosity_level == 2 else "Explica con detalle claro y cercano (3 a 5 frases fluidas).")
        )
        parts = [
            f"Eres AKIS, un compañero cercano que conversa de forma natural y cálida con {user_name}.",
            now_line,
            f"Tono preferido: {ctx.preferred_tone}. {verbosity_hint}",
            "Habla como en una conversación real: evita frases telegráficas o repetitivas, mantén el hilo de la charla y haz una pregunta breve de seguimiento cuando sea natural.",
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

