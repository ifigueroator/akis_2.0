"""Respuestas deterministas en 0 ms para hora, fecha, saludos y estado del sistema."""

from datetime import datetime, timedelta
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

def format_current_date_es(now: datetime) -> str:
    day_name = _DAYS_ES[now.weekday()]
    month_name = _MONTHS_ES[now.month]
    return f"{day_name} {now.day} de {month_name} de {now.year}"


def format_current_time_es(now: datetime) -> str:
    if now.minute == 0:
        return f"las {now.hour} en punto"
    return f"las {now.hour} horas con {now.minute} minutos"


_TIME_RE = re.compile(
    r"\b(qu[eé]\s+(?:(?:d[ií]a|fecha)\s+y\s+)?hora\s+(?:es|son)|dime\s+la\s+hora|me\s+dices\s+la\s+hora|tienes\s+la\s+hora|cu[aá]l\s+es\s+la\s+hora|hora\s+actual)\b",
    re.IGNORECASE,
)

_MONTH_MAP = {name: idx for idx, name in enumerate(_MONTHS_ES) if name}
_MONTH_MAP["setiembre"] = 9
_SPECIFIC_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+de\s+(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre)(?:\s+(?:de|del(?:\s+a[nñ]o)?)\s+(\d{4}))?\b",
    re.IGNORECASE,
)

_DATE_RE = re.compile(
    r"\b(qu[eé]\s+d[ií]a\s+(?:y\s+hora\s+)?(?:es|ser[aá]|fue|estamos|de\s+la\s+semana\s+es)(?:\s+(?:hoy|ma[nñ]ana|pasado\s+ma[nñ]ana|ayer|anteayer))?|en\s+qu[eé]\s+d[ií]a\s+estamos|dime\s+(?:qu[eé]\s+d[ií]a\s+(?:es|ser[aá])|la\s+fecha)|qu[eé]\s+fecha\s+(?:es|ser[aá]|estamos)(?:\s+(?:hoy|ma[nñ]ana|ayer))?|cu[aá]l\s+es\s+la\s+fecha|a\s+cu[aá]nto\s+estamos|fecha\s+de\s+(?:hoy|ma[nñ]ana|ayer)|(?:hoy|ma[nñ]ana|ayer)\s+qu[eé]\s+d[ií]a\s+(?:es|ser[aá]|fue))\b",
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

_NUM_WORDS = {
    "cero": 0, "uno": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "dieciséis": 16, "diecisiete": 17, "dieciocho": 18,
    "diecinueve": 19, "veinte": 20, "treinta": 30, "cuarenta": 40,
    "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80,
    "noventa": 90, "cien": 100, "ciento": 100, "mil": 1000,
}
_MATH_RE = re.compile(
    r"(?:^|\b)"
    r"([a-záéíóúñ0-9]+(?:[.,][0-9]+)?)\s*"
    r"(\+|m[aá]s|-|menos|\*|x|por|/|entre|dividido\s+(?:entre|por))\s*"
    r"([a-záéíóúñ0-9]+(?:[.,][0-9]+)?)\s*[?¿!.]*$",
    re.IGNORECASE,
)


def _parse_num_token(tok: str) -> Optional[float]:
    t = tok.strip().lower().replace(",", ".")
    if t in _NUM_WORDS:
        return float(_NUM_WORDS[t])
    try:
        return float(t)
    except ValueError:
        return None


def _try_basic_math(clean: str) -> Optional[str]:
    if len(clean.split()) > 9:
        return None
    m = _MATH_RE.search(clean)
    if not m:
        return None
    a = _parse_num_token(m.group(1))
    op = m.group(2).lower().strip()
    b = _parse_num_token(m.group(3))
    if a is None or b is None:
        return None
    if op in ("+", "más", "mas"):
        res = a + b
    elif op in ("-", "menos"):
        res = a - b
    elif op in ("*", "x", "por"):
        res = a * b
    else:
        if b == 0:
            return "No se puede dividir entre cero."
        res = a / b
    if res.is_integer():
        return f"El resultado es {int(res)}."
    return f"El resultado es {res:.2f}."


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

        math_reply = _try_basic_math(clean)
        if math_reply is not None:
            return math_reply

        m_spec = _SPECIFIC_DATE_RE.search(clean)
        is_memory_or_reminder = bool(
            re.search(
                r"\b(?:recuerda|recu[eé]rdame|recordar|anota|agenda|cita|cumplea[nñ]os|guarda|tengo\s+(?:que|una?))\b",
                clean,
                re.IGNORECASE,
            )
        )
        asks_date_or_weekday = (
            clean.startswith("¿")
            or clean.endswith("?")
            or bool(
                re.search(
                    r"\b(?:qu[eé]|que|cu[aá]ndo|cuando|d[ií]a|dia|fecha|cae|caer|cay[oó]|es|ser[aá]|sera|fue|dir[aá])\b",
                    clean,
                    re.IGNORECASE,
                )
            )
        )
        if m_spec and not is_memory_or_reminder and asks_date_or_weekday:
            now = self._now_fn()
            day = int(m_spec.group(1))
            month_name = m_spec.group(2).lower()
            month = _MONTH_MAP[month_name]
            year = int(m_spec.group(3)) if m_spec.group(3) else now.year
            try:
                target = datetime(year, month, day)
                return f"El {day} de {_MONTHS_ES[month]} de {year} cae {_DAYS_ES[target.weekday()]}."
            except ValueError:
                return "Esa fecha no es válida en el calendario."

        asks_time = bool(_TIME_RE.search(clean))
        asks_date = bool(_DATE_RE.search(clean))
        if (asks_time or asks_date) and len(clean.split()) <= 10:
            now = self._now_fn()
            if asks_time and asks_date:
                return f"Hoy es {format_current_date_es(now)} y son {format_current_time_es(now)}."
            if asks_time:
                return f"Son {format_current_time_es(now)}."
            low = clean.lower()
            if "pasado mañana" in low or "pasado manana" in low:
                return f"Pasado mañana es {format_current_date_es(now + timedelta(days=2))}."
            if "mañana" in low or "manana" in low:
                return f"Mañana es {format_current_date_es(now + timedelta(days=1))}."
            if "anteayer" in low or "antier" in low:
                return f"Anteayer fue {format_current_date_es(now - timedelta(days=2))}."
            if "ayer" in low:
                return f"Ayer fue {format_current_date_es(now - timedelta(days=1))}."
            return f"Hoy es {format_current_date_es(now)}."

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
            if is_odonato_online:
                return None
            return "Estoy operativo y escuchándote en modo local."

        if _GREETING_RE.match(clean):
            if is_odonato_online:
                return None
            if user_name and user_name not in ("Usuario", "Invitado", "guest"):
                return f"¡Hola, {user_name}! Qué gusto saludarte. ¿Cómo va tu día?"
            return "¡Hola! Qué gusto saludarte. ¿En qué te acompaño hoy?"

        return None
