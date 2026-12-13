"""Respuestas deterministas en 0 ms para hora, fecha, saludos y estado del sistema."""

from datetime import datetime
import re
from typing import Callable, Optional

_DAYS_ES = (
    "lunes",
    "martes",
    "miércoles",
    "jueves",
    "viernes",
    "sábado",
    "domingo",
)

_MONTHS_ES = (
    "",
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)

_TIME_RE = re.compile(
    r"\b(qu[eé]\s+hora\s+(?:es|son)|dime\s+la\s+hora|me\s+dices\s+la\s+hora|tienes\s+la\s+hora|cu[aá]l\s+es\s+la\s+hora|hora\s+actual)\b",
    re.IGNORECASE,
)

_DATE_RE = re.compile(
    r"\b(qu[eé]\s+d[ií]a\s+es(\s+hoy)?|qu[eé]\s+fecha\s+es(\s+hoy)?|a\s+cu[aá]nto\s+estamos|fecha\s+de\s+hoy)\b",
    re.IGNORECASE,
)

_STATUS_RE = re.compile(
    r"^\s*[¡¿]?(?:robot|akis)?[\s,¡¿]*(?:c[oó]mo\s+est[aá]s|c[oó]mo\s+anda\s+todo|cu[aá]l\s+es\s+tu\s+estado|est[aá]s\s+(?:listo|activo|ah[ií]|operativo)|me\s+escuchas)[\s?!.]*$",
    re.IGNORECASE,
)

_WHO_AM_I_RE = re.compile(
    r"\b(qui[eé]n\s+soy|sabes\s+qui[eé]n\s+soy|sabes\s+qu[eé]\s+soy|me\s+reconoces|c[oó]mo\s+me\s+llamo)\b",
    re.IGNORECASE,
)

_WHAT_SEE_RE = re.compile(
    r"\b(qu[eé]\s+ves|a\s+qui[eé]n\s+ves|qu[eé]\s+hay\s+frente\s+a\s+ti|ves\s+algo|me\s+ves)\b",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^\s*[¡¿]?(?:hola(?:\s+(?:robot|akis))?|buenos\s+d[ií]as|buenas\s+tardes|buenas\s+noches|qu[eé]\s+tal|hey\s+(?:robot|akis))[\s!.,?]*$",
    re.IGNORECASE,
)


class FastPathResponder:
    """Resuelve consultas triviales de forma determinista y sin latencia de LLM."""

    def __init__(self, now_fn: Optional[Callable[[], datetime]] = None) -> None:
        self._now_fn = now_fn or datetime.now

    def try_respond(
        self,
        text: str,
        *,
        user_name: str = "Usuario",
        is_odonato_online: bool = True,
    ) -> Optional[str]:
        clean = text.strip()
        if not clean:
            return None

        if _TIME_RE.search(clean):
            now = self._now_fn()
            if now.minute == 0:
                return f"Son las {now.hour} en punto."
            return f"Son las {now.hour} horas con {now.minute} minutos."

        if _DATE_RE.search(clean):
            now = self._now_fn()
            day_name = _DAYS_ES[now.weekday()]
            month_name = _MONTHS_ES[now.month]
            return f"Hoy es {day_name} {now.day} de {month_name} de {now.year}."

        asks_who = bool(_WHO_AM_I_RE.search(clean))
        asks_see = bool(_WHAT_SEE_RE.search(clean))
        if asks_who or asks_see:
            known = bool(user_name and user_name not in ("Usuario", "Invitado", "guest"))
            if asks_see and asks_who:
                if known:
                    return (
                        f"Eres {user_name}. Te veo frente a la cámara; "
                        "mi visión local reconoce rostros, aunque no describe otros objetos."
                    )
                return "Aún no te tengo identificado frente a la cámara; mírame un momento para reconocerte."
            if asks_who:
                return f"Eres {user_name}." if known else "Aún no te tengo identificado en esta sesión."
            if known:
                return f"Te veo a ti, {user_name}, frente a la cámara. Mi visión local reconoce rostros."
            return "No veo a nadie identificado en este momento frente a la cámara."

        if _STATUS_RE.match(clean):
            odonato_txt = "conectado a Odonato" if is_odonato_online else "trabajando en modo local sin Odonato"
            return f"Estoy operativo y escuchándote, {odonato_txt}."

        if _GREETING_RE.match(clean):
            if user_name and user_name not in ("Usuario", "Invitado", "guest"):
                return f"¡Hola, {user_name}! Estoy listo para ayudarte."
            return "¡Hola! Estoy listo para ayudarte."

        return None
