"""Construcción acotada del prompt personalizado sin revelar datos de otros usuarios."""

from src.interfaces.odonato import CognitiveContext


class ContextBuilder:
    """Construye un system prompt compacto (compatible con LLM local y Odonato)."""

    def build_system_prompt(self, ctx: CognitiveContext, *, user_name: str = "Usuario") -> str:
        if ctx.person_id == "guest":
            return (
                "Eres AKIS, un robot asistente amable y claro para acompañamiento de adultos mayores. "
                "Estás interactuando con un invitado sin perfil privado cargado. "
                "No reveles información personal de ningún usuario."
            )

        parts = [
            f"Eres AKIS, robot asistente cercano para {user_name}.",
            f"Tono preferido: {ctx.preferred_tone}. Nivel de detalle: {ctx.verbosity_level}/3.",
            "No realices diagnósticos médicos ni modifiques tratamientos o dosis.",
        ]
        if ctx.bio_summary:
            parts.append(f"Resumen: {ctx.bio_summary[:280]}")
        if ctx.facts:
            parts.append("Datos conocidos: " + "; ".join(ctx.facts[:5]))
        if ctx.negative_guidelines:
            parts.append("Restricciones a respetar: " + "; ".join(ctx.negative_guidelines[:5]))
        if ctx.memories:
            parts.append("Recuerdos relevantes: " + " | ".join(ctx.memories[:5]))
        return "\n".join(parts)

