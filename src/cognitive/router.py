"""Enrutador local-first con sugerencia explícita de consulta al servidor central Odonato."""

from dataclasses import dataclass
from enum import Enum
import re


class RouteTarget(str, Enum):
    LOCAL_IMMEDIATE = "local_immediate"
    SUGGEST_REMOTE = "suggest_remote"
    REMOTE_ASYNC = "remote_async"


@dataclass(frozen=True)
class RouteDecision:
    target: RouteTarget
    reason: str


_EXPLICIT_ODONATO_RE = re.compile(
    r"\b(consulta\s+a\s+odonato|pregunta\s+a\s+odonato|busca\s+en\s+odonato|servidor\s+central)\b",
    re.IGNORECASE,
)

_NEED_MORE_INFO_RE = re.compile(
    r"\b(necesito\s+m[aá]s\s+informaci[oó]n|m[aá]s\s+detalle|no\s+me\s+qued[oó]\s+claro|quiero\s+saber\s+m[aá]s|respuesta\s+m[aá]s\s+completa|no\s+es\s+suficiente|profundiza|investiga|b[uú]s?ca\s+la\s+respuesta)\b",
    re.IGNORECASE,
)


class QueryRouter:
    """Usa siempre el motor local por defecto; solo sugiere o delega a Odonato si el usuario lo pide."""

    def classify(self, text: str) -> RouteDecision:
        clean = text.strip()
        if not clean:
            return RouteDecision(RouteTarget.LOCAL_IMMEDIATE, "empty_input")
        if _EXPLICIT_ODONATO_RE.search(clean):
            return RouteDecision(RouteTarget.REMOTE_ASYNC, "explicit_odonato_request")
        if _NEED_MORE_INFO_RE.search(clean):
            return RouteDecision(RouteTarget.SUGGEST_REMOTE, "user_needs_more_info")
        return RouteDecision(RouteTarget.LOCAL_IMMEDIATE, "local_default")
