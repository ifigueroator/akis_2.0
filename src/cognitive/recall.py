"""Consulta por voz de conversaciones pasadas locales con selección pendiente y resumen."""

from datetime import datetime, timedelta
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.biometrics.session import ActiveSession
from src.core.errors import SecurityBoundaryError
from src.interfaces.biometrics import IdentityState

from .bridge import CognitiveContextBridge

_ORDINAL_WORDS = ("uno", "dos", "tres", "cuatro", "cinco")

_REMEMBER_RE = re.compile(
    r"^\s*(?:recuerd[ae](?:\s+que)?|anot[ae](?:\s+que)?|guard[ae](?:\s+que)?)\s+(.+)$",
    re.IGNORECASE,
)

_RECALL_RE = re.compile(
    r"(?:"
    r"(?:te\s+acuerdas|guardas|recuerdas)\s+(?:de\s+)?(?:qu[eé]\s+(?:hablamos|conversamos)|cuando\s+(?:hablamos|conversamos))"
    r"|(?:(?:todo\s+)?lo\s+que|qu[eé]|de\s+qu[eé]|cu[aá]les?\s+fueron)\s+(?:hablamos|conversamos|platicamos|dijimos)"
    r"|(?:est[aá]bamos|estuvimos)\s+(?:hablando|conversando)"
    r"|(?:hace\s+un\s+(?:rato|momento|instante)|hace\s+(?:unos\s+momentos|poco)|reci[eé]n|ahorita|m[aá]s\s+temprano|hace\s+unas\s+horas)\s+(?:.*?)(?:habl|convers|dij|mencion)"
    r"|conversaciones\s+(?:pasadas|anteriores|de\s+ayer|de\s+hoy)"
    r"|historial\s+de\s+conversaciones"
    r")",
    re.IGNORECASE,
)

_TOPIC_EXTRACT_RE = re.compile(
    r"\b(?:sobre|acerca\s+de|cuando\s+hablamos\s+de(?:l)?|lo\s+de(?:l)?|habl(?:ando|amos)\s+(?:algo\s+)?de(?:l)?)\s+([a-záéíóúñ0-9\s,-]{3,60})",
    re.IGNORECASE,
)

_ORDINAL_PATTERNS: List[Tuple[re.Pattern[str], int]] = [
    (re.compile(r"\b(primer[oa]?|uno|opci[oó]n\s*1|1)\b", re.IGNORECASE), 0),
    (re.compile(r"\b(segund[oa]?|dos|opci[oó]n\s*2|2)\b", re.IGNORECASE), 1),
    (re.compile(r"\b(tercer[oa]?|tres|opci[oó]n\s*3|3)\b", re.IGNORECASE), 2),
    (re.compile(r"\b(cuart[oa]?|cuatro|opci[oó]n\s*4|4)\b", re.IGNORECASE), 3),
    (re.compile(r"\b(quint[oa]?|cinco|opci[oó]n\s*5|5)\b", re.IGNORECASE), 4),
    (re.compile(r"\b([uú]ltim[oa]?)\b", re.IGNORECASE), -1),
]

_CANCEL_RE = re.compile(
    r"^\s*(ningun[oa]?|olv[ií]dalo|cancelar?|no\s+gracias|deja(?:\s+as[ií])?|no)\s*[.!?]*$",
    re.IGNORECASE,
)
_YES_RE = re.compile(r"^\s*(s[ií]|c|se|claro|dale|por\s+favor|ok|bueno)\b", re.IGNORECASE)
_STOP_WORDS = {
    "ayer",
    "hoy",
    "anteayer",
    "antier",
    "semana",
    "ultima",
    "última",
    "vez",
    "dias",
    "días",
    "algo",
    "eso",
    "esto",
    "que",
    "qué",
    "era",
    "fue",
    "rato",
    "momento",
    "momentos",
    "instante",
    "poco",
    "ahorita",
    "temprano",
    "recien",
    "recién",
}


def _compact_topic(query: str, max_len: int = 44) -> str:
    clean = re.sub(r"[¿?¡!]+", "", query).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rsplit(" ", 1)[0].strip() + "..."


def _compact_summary(reply: str, max_len: int = 220) -> str:
    clean = re.sub(r"[*_`#]+", "", reply).strip()
    clean = re.sub(r"\s+", " ", clean)
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len]
    last_dot = cut.rfind(".")
    if last_dot >= 60:
        return cut[: last_dot + 1].strip()
    return cut.rsplit(" ", 1)[0].strip() + "."


class ConversationRecallManager:
    """Gestiona guardado local de charlas, búsqueda por fecha/tema y selección pendiente."""

    def __init__(
        self,
        bridge: CognitiveContextBridge,
        *,
        selection_ttl_s: float = 45.0,
        now_fn: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.bridge = bridge
        self.selection_ttl_s = selection_ttl_s
        self._now_fn = now_fn or (lambda: datetime.now().astimezone())

        self.pending_options: List[Dict[str, Any]] = []
        self.pending_expires_at: float = 0.0
        self.awaiting_broaden_search: bool = False
        self._pending_owner: Optional[Tuple[Optional[str], Optional[str]]] = None

    @staticmethod
    def _owner_key(session: Optional[ActiveSession]) -> Optional[Tuple[Optional[str], Optional[str]]]:
        if session is None or not session.person_id:
            return None
        return (session.person_id, getattr(session, "session_id", None))

    def clear_pending(self) -> None:
        self.pending_options = []
        self.pending_expires_at = 0.0
        self.awaiting_broaden_search = False
        self._pending_owner = None

    async def save_turn_summary(
        self,
        session: Optional[ActiveSession],
        user_query: str,
        assistant_reply: str,
    ) -> None:
        """Persiste localmente un turno sustantivo sin interrumpir si el aprendizaje está pausado."""
        if not user_query.strip() or not assistant_reply.strip():
            return
        topic = _compact_topic(user_query)
        summary = _compact_summary(assistant_reply)
        memory_text = f"Tema: {topic}. Resumen: {summary}"
        try:
            await self.bridge.record_memory(
                session,
                memory_text,
                source="akis_conversation",
                auto_save=True,
                metadata={
                    "kind": "conversation",
                    "topic": topic,
                    "summary": summary,
                    "session_id": getattr(session, "session_id", None),
                },
                created_at=self._now_fn(),
            )
        except Exception:
            pass

    def _parse_date_range(self, text: str) -> Tuple[Optional[datetime], Optional[datetime], str]:
        low = text.lower()
        now = self._now_fn()
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

        if "anteayer" in low or "antier" in low:
            start = today_start - timedelta(days=2)
            return start, start + timedelta(days=1), "anteayer"
        if "ayer" in low:
            start = today_start - timedelta(days=1)
            return start, today_start, "ayer"
        if "hoy" in low or any(
            k in low
            for k in (
                "hace un rato",
                "hace un momento",
                "hace unos momentos",
                "hace un instante",
                "hace poco",
                "ahorita",
                "recién",
                "recien",
                "más temprano",
                "mas temprano",
                "hace unas horas",
                "estábamos",
                "estabamos",
            )
        ):
            return today_start, today_start + timedelta(days=1), "hoy"
        if "esta semana" in low or "últimos días" in low or "ultimos dias" in low:
            return today_start - timedelta(days=7), now + timedelta(minutes=1), "los últimos días"
        return today_start - timedelta(days=30), now + timedelta(minutes=1), "recientemente"

    def _parse_topic(self, text: str) -> Optional[str]:
        m = _TOPIC_EXTRACT_RE.search(text)
        if not m:
            return None
        words = [w for w in m.group(1).strip(" ?.,!").split() if w.lower() not in _STOP_WORDS]
        return " ".join(words) if words else None

    @staticmethod
    def _format_summary(item: Dict[str, Any]) -> str:
        meta = item.get("metadata") or {}
        topic = str(meta.get("topic") or "").strip()
        summary = str(meta.get("summary") or "").strip()
        if topic and summary:
            return f"Sobre {topic}: {summary}"
        return str(item.get("memory_text") or "").strip()

    async def _present_results(
        self,
        items: List[Dict[str, Any]],
        label: str,
        *,
        can_broaden: bool,
        owner: Optional[Tuple[Optional[str], Optional[str]]] = None,
    ) -> str:
        if not items:
            if can_broaden:
                self.awaiting_broaden_search = True
                self.pending_expires_at = time.monotonic() + self.selection_ttl_s
                self._pending_owner = owner
                return f"No tengo conversaciones guardadas de {label}. ¿Quieres que busque en los últimos días?"
            self.clear_pending()
            return "No encontré conversaciones anteriores guardadas para esa consulta."

        if len(items) == 1:
            self.clear_pending()
            return self._format_summary(items[0])

        self.pending_options = items[:5]
        self.pending_expires_at = time.monotonic() + self.selection_ttl_s
        self.awaiting_broaden_search = False
        self._pending_owner = owner

        parts = []
        for idx, item in enumerate(self.pending_options):
            meta = item.get("metadata") or {}
            topic = str(meta.get("topic") or _compact_topic(str(item.get("memory_text", ""))))
            parts.append(f"{_ORDINAL_WORDS[idx]}, {topic}")

        if len(parts) > 1:
            joined = ", ".join(parts[:-1]) + f" y {parts[-1]}"
        else:
            joined = parts[0]
        return f"Encontré {len(self.pending_options)} temas de {label}: {joined}. ¿Cuál quieres escuchar?"

    async def handle_if_applicable(self, text: str, session: Optional[ActiveSession]) -> Optional[str]:
        """Procesa recordatorios explícitos, consultas de historial y selecciones pendientes."""
        clean = text.strip()
        if not clean:
            return None

        owner = self._owner_key(session)
        if self._pending_owner is not None and (
            owner != self._pending_owner
            or session is None
            or session.state != IdentityState.AUTHENTICATED
            or session.expires_at <= datetime.now().astimezone()
            or await self.bridge.cache.get_user_role(session.person_id) is None
            or time.monotonic() > self.pending_expires_at
        ):
            self.clear_pending()

        # 1. Ampliar búsqueda si antes no hubo resultados en un día específico
        if self.awaiting_broaden_search:
            self.awaiting_broaden_search = False
            if _YES_RE.search(clean):
                now = self._now_fn()
                items = await self.bridge.search_past_conversations(
                    session,
                    start_utc=now - timedelta(days=30),
                    end_utc=now + timedelta(minutes=1),
                    limit=5,
                )
                return await self._present_results(items, "los últimos días", can_broaden=False, owner=owner)
            if _CANCEL_RE.match(clean):
                self.clear_pending()
                return "De acuerdo."
            self.clear_pending()

        # 2. Selección pendiente con timeout
        if self.pending_options:
            if time.monotonic() > self.pending_expires_at:
                self.clear_pending()
            else:
                if _CANCEL_RE.match(clean):
                    self.clear_pending()
                    return "De acuerdo, dejamos el historial ahí."

                chosen_idx: Optional[int] = None
                for pat, idx in _ORDINAL_PATTERNS:
                    if pat.search(clean):
                        chosen_idx = len(self.pending_options) - 1 if idx == -1 else idx
                        break

                if chosen_idx is not None and 0 <= chosen_idx < len(self.pending_options):
                    item = self.pending_options[chosen_idx]
                    self.clear_pending()
                    return self._format_summary(item)

                # Búsqueda por tema dentro de las opciones pendientes
                terms = [t.lower() for t in re.findall(r"[a-záéíóúñ0-9]{3,}", clean) if t.lower() not in {"opción", "opcion", "tema", "sobre", "quiero", "escuchar"}]
                if terms:
                    best_score = 0
                    best_item: Optional[Dict[str, Any]] = None
                    for item in self.pending_options:
                        meta = item.get("metadata") or {}
                        haystack = f"{meta.get('topic', '')} {meta.get('summary', '')} {item.get('memory_text', '')}".lower()
                        score = sum(1 for t in terms if t in haystack)
                        if score > best_score:
                            best_score = score
                            best_item = item
                    if best_item is not None and best_score > 0:
                        self.clear_pending()
                        return self._format_summary(best_item)

                # Si no coincide con selección ni cancelación, limpiar y dejar pasar la nueva pregunta
                self.clear_pending()

        # 3. Guardar recuerdo explícito ("recuerda que...")
        m_rem = _REMEMBER_RE.match(clean)
        if m_rem:
            fact = m_rem.group(1).strip()
            try:
                await self.bridge.record_memory(
                    session,
                    fact,
                    source="akis_explicit_remember",
                    consent_granted=True,
                    auto_save=False,
                    metadata={
                        "kind": "fact",
                        "topic": _compact_topic(fact),
                        "summary": fact,
                        "session_id": getattr(session, "session_id", None),
                    },
                )
                return f"Anotado, lo recordaré: {fact}."
            except SecurityBoundaryError as exc:
                msg = str(exc).lower()
                if "pausado" in msg:
                    return "Tu aprendizaje cognitivo está pausado, así que no guardaré ese recuerdo."
                return "Para guardar recuerdos personales necesito verificar tu identidad primero."
            except Exception:
                return "No pude guardar ese recuerdo en este momento."

        # 4. Consulta sobre conversaciones pasadas
        if _RECALL_RE.search(clean):
            if session is None or not session.person_id or session.state != IdentityState.AUTHENTICATED:
                return "Para revisar tus conversaciones anteriores necesito verificar tu identidad primero."
            start_dt, end_dt, label = self._parse_date_range(clean)
            topic = self._parse_topic(clean)
            items = await self.bridge.search_past_conversations(
                session,
                start_utc=start_dt,
                end_utc=end_dt,
                topic=topic,
                limit=5,
            )
            if not items and topic:
                items = await self.bridge.search_past_conversations(
                    session,
                    start_utc=start_dt,
                    end_utc=end_dt,
                    topic=None,
                    limit=5,
                )
            can_broaden = label in ("ayer", "anteayer", "hoy")
            return await self._present_results(items, label, can_broaden=can_broaden, owner=owner)

        return None
