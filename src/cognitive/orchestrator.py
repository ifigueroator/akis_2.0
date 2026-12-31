"""Orquestador local-first con sugerencia y confirmación del usuario para Odonato."""

import asyncio
from dataclasses import dataclass, field
import re
from typing import Awaitable, Callable, Dict, Optional

from src.ai_local.service import LocalAIService
from src.biometrics.session import ActiveSession
from src.core.logging import get_logger
from src.interfaces.ai import AIRequest

from .bridge import CognitiveContextBridge
from .context_builder import ContextBuilder
from .conversation_memory import ShortTermMemory
from .fast_path import FastPathResponder
from .recall import ConversationRecallManager
from .remote_tasks import RemoteTaskManager
from .router import QueryRouter, RouteTarget

logger = get_logger("cognitive.orchestrator")

_CONFIRM_RE = re.compile(
    r"^\s*(s[ií]|c|se|claro|por\s+favor|dale|ok|bueno|cons[uú]ltalo|hazlo|adelante|est[aá]\s+bien|perfecto|correcto|bien)\b",
    re.IGNORECASE,
)
_DECLINE_RE = re.compile(
    r"^\s*(no|no\s+gracias|est[aá]\s+mal|mal|incorrecto|no\s+est[aá]\s+bien|deja|olv[ií]dalo)\b",
    re.IGNORECASE,
)
_LEADING_WAKE_RE = re.compile(
    r"^\s*(?:robot\w*|robod|robop|robote|rebote|roboto|robor|rod|robo|rode|rolo|rodo|robert|roo|rue|cropot|akis)[\s,.:;-]*",
    re.IGNORECASE,
)
_STANDALONE_Q_RE = re.compile(
    r"^\s*[¿¡]?(?:cu[aá]nt[oa]s?|quanto|qu[eé]\s+es|qui[eé]n\s+es|d[oó]nde\s+(?:est[aá]|queda)|cu[aá]l\s+es|traduce|explica|define)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(.+?(?:[.!?]+(?=\s|$)|\n|[,;:](?=\s)))\s*", re.DOTALL)


def _pop_ready_sentence(buffer: str) -> tuple[Optional[str], str]:
    """Extrae una frase completa o cláusula larga lista para sintetizar con Piper."""
    m = _SENTENCE_SPLIT_RE.match(buffer)
    if not m:
        return None, buffer
    candidate = m.group(1).strip()
    if not candidate:
        return None, buffer[m.end() :]
    last_ch = candidate[-1]
    if last_ch in ",;:" and len(candidate) < 48:
        return None, buffer
    if last_ch in ".!?" and len(candidate) < 6:
        return None, buffer
    return candidate, buffer[m.end() :]


@dataclass(frozen=True)
class TurnResult:
    immediate_text: str
    source: str  # "local" | "delegated_async"
    remote_task_id: Optional[str] = None
    ask_feedback: bool = False


@dataclass
class _SessionTurnState:
    short_term: ShortTermMemory
    last_user_query: Optional[str] = None
    awaiting_remote_confirmation: bool = False
    awaiting_response_feedback: bool = False


class ConversationOrchestrator:
    """Responde siempre con IA local y sugiere consultar a Odonato cuando el usuario pide más detalle."""

    def __init__(
        self,
        router: QueryRouter,
        local_ai: LocalAIService,
        cognitive_bridge: CognitiveContextBridge,
        remote_tasks: RemoteTaskManager,
        context_builder: Optional[ContextBuilder] = None,
        short_term: Optional[ShortTermMemory] = None,
        is_odonato_online_fn: Optional[Callable[[], bool]] = None,
        fast_path: Optional[FastPathResponder] = None,
        recall: Optional[ConversationRecallManager] = None,
        prefer_remote_when_online: bool = False,
    ) -> None:
        self.router = router
        self.local_ai = local_ai
        self.bridge = cognitive_bridge
        self.remote_tasks = remote_tasks
        self.context_builder = context_builder or ContextBuilder()
        self._max_turns = short_term.max_turns if short_term is not None else 6
        self._default_short_term = short_term or ShortTermMemory(max_turns=self._max_turns)
        self.is_odonato_online_fn = is_odonato_online_fn or (lambda: True)
        self.fast_path = fast_path or FastPathResponder()
        self.recall = recall or ConversationRecallManager(cognitive_bridge)
        self.prefer_remote_when_online = prefer_remote_when_online

        self._session_states: Dict[str, _SessionTurnState] = {
            "guest:none": _SessionTurnState(short_term=self._default_short_term)
        }
        self._active_key: str = "guest:none"

    @staticmethod
    def _session_key(session: Optional[ActiveSession]) -> str:
        if session is None or not session.person_id:
            sid = getattr(session, "session_id", None) if session is not None else None
            return f"guest:{sid or 'none'}"
        return f"{session.person_id}:{getattr(session, 'session_id', 'none')}"

    def _state_for(self, session: Optional[ActiveSession]) -> _SessionTurnState:
        key = self._session_key(session)
        if key not in self._session_states:
            # Limitar estados cacheados en RAM para evitar acumulación entre invitados consecutivos
            if len(self._session_states) >= 8:
                oldest = next(iter(self._session_states))
                if oldest != key:
                    self._session_states.pop(oldest, None)
            self._session_states[key] = _SessionTurnState(short_term=ShortTermMemory(max_turns=self._max_turns))
        self._active_key = key
        return self._session_states[key]

    def reset_session(self, session: Optional[ActiveSession] = None) -> None:
        """Limpia el estado efímero de la sesión indicada (o del invitado actual)."""
        key = self._session_key(session)
        self._session_states.pop(key, None)
        if key == "guest:none":
            self._session_states["guest:none"] = _SessionTurnState(
                short_term=ShortTermMemory(max_turns=self._max_turns)
            )
        if self._active_key == key:
            self._active_key = "guest:none"
        self.recall.clear_pending()

    @property
    def _active_state(self) -> _SessionTurnState:
        return self._session_states.setdefault(
            self._active_key,
            _SessionTurnState(short_term=ShortTermMemory(max_turns=self._max_turns)),
        )

    @property
    def short_term(self) -> ShortTermMemory:
        return self._active_state.short_term

    @property
    def last_user_query(self) -> Optional[str]:
        return self._active_state.last_user_query

    @last_user_query.setter
    def last_user_query(self, value: Optional[str]) -> None:
        self._active_state.last_user_query = value

    @property
    def awaiting_remote_confirmation(self) -> bool:
        return self._active_state.awaiting_remote_confirmation

    @awaiting_remote_confirmation.setter
    def awaiting_remote_confirmation(self, value: bool) -> None:
        self._active_state.awaiting_remote_confirmation = value

    @property
    def awaiting_response_feedback(self) -> bool:
        return self._active_state.awaiting_response_feedback

    @awaiting_response_feedback.setter
    def awaiting_response_feedback(self, value: bool) -> None:
        self._active_state.awaiting_response_feedback = value

    def clear_pending_feedback(self) -> None:
        for st in self._session_states.values():
            st.awaiting_response_feedback = False

    def _build_ai_request(
        self,
        prompt_text: str,
        system_prompt: str,
        person_id: str,
        state: _SessionTurnState,
    ) -> AIRequest:
        history = state.short_term.as_messages()[:-1]
        noise = {"si", "sí", "no", "ok", "gracias", "perfecto, quedo atento a tu próxima pregunta."}
        substantive = [
            m for m in history
            if len(m["content"].split()) >= 2 and m["content"].strip().lower() not in noise
        ][-6:]
        if substantive and not _STANDALONE_Q_RE.match(prompt_text):
            ctx_lines = "\n".join(
                f"{'Usuario' if m.get('role') == 'user' else 'AKIS'}: {m['content'][:220]}"
                for m in substantive
            )
            enriched = f"Conversación reciente:\n{ctx_lines}\n\nUsuario ahora: {prompt_text}"
        else:
            enriched = prompt_text
        return AIRequest(prompt=enriched, system_prompt=system_prompt, person_id=person_id)

    async def _submit_remote(
        self,
        query_text: str,
        system_prompt: str,
        person_id: str,
        state: _SessionTurnState,
        session_id: Optional[str] = None,
    ) -> TurnResult:
        if not self.is_odonato_online_fn():
            msg = "En este momento no tengo conexión con el servidor central Odonato, pero puedo seguir ayudándote localmente."
            state.short_term.add_assistant(msg)
            return TurnResult(immediate_text=msg, source="local")

        req = self._build_ai_request(query_text, system_prompt, person_id, state)
        try:
            task_id = await self.remote_tasks.submit(req, session_id=session_id)
            ack = "Perfecto, voy a consultar al servidor central Odonato y te aviso en cuanto tenga la respuesta."
            state.short_term.add_assistant(ack)
            return TurnResult(immediate_text=ack, source="delegated_async", remote_task_id=task_id)
        except Exception:
            msg = "No pude enviar la consulta al servidor central Odonato en este momento."
            state.short_term.add_assistant(msg)
            return TurnResult(immediate_text=msg, source="local")

    def record_proactive_message(self, session: Optional[ActiveSession], text: str) -> None:
        """Registra en memoria de corto plazo la pregunta proactiva para dar contexto a la respuesta."""
        if not text.strip():
            return
        state = self._state_for(session)
        state.short_term.add_assistant(text.strip())

    async def handle_user_turn(
        self,
        text: str,
        session: Optional[ActiveSession],
        *,
        on_sentence: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> TurnResult:
        state = self._state_for(session)
        session_id = getattr(session, "session_id", None) if session is not None else None
        clean_text = _LEADING_WAKE_RE.sub("", text).strip() or text.strip()
        state.short_term.add_user(clean_text)
        decision = self.router.classify(clean_text)
        use_remote_mem = decision.target == RouteTarget.REMOTE_ASYNC or state.awaiting_remote_confirmation
        ctx = await self.bridge.resolve_context(session, clean_text, use_remote_memory=use_remote_mem)
        user_name = session.display_name if session else "Usuario"
        system_prompt = self.context_builder.build_system_prompt(ctx, user_name=user_name)

        # 1. Si estábamos esperando confirmación para consultar a Odonato
        if state.awaiting_remote_confirmation:
            state.awaiting_remote_confirmation = False
            if _CONFIRM_RE.search(clean_text):
                topic = state.last_user_query or clean_text
                return await self._submit_remote(topic, system_prompt, ctx.person_id, state, session_id=session_id)
            if _DECLINE_RE.search(clean_text):
                msg = "De acuerdo, nos quedamos con la respuesta local. Avísame si necesitas algo más."
                state.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")

        # 1b. Si estábamos esperando feedback sobre la respuesta anterior
        if state.awaiting_response_feedback:
            state.awaiting_response_feedback = False
            if _CONFIRM_RE.search(clean_text):
                msg = "Perfecto, quedo atento a tu próxima pregunta."
                state.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")
            if _DECLINE_RE.search(clean_text):
                if not self.is_odonato_online_fn():
                    msg = "En este momento no tengo conexión con Odonato para buscar más información."
                    state.short_term.add_assistant(msg)
                    return TurnResult(immediate_text=msg, source="local")
                state.awaiting_remote_confirmation = True
                msg = "¿Quieres que busque más información en Odonato?"
                state.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")

        # 2. Clasificación del turno actual
        if decision.target == RouteTarget.REMOTE_ASYNC:
            return await self._submit_remote(clean_text, system_prompt, ctx.person_id, state, session_id=session_id)

        if decision.target == RouteTarget.SUGGEST_REMOTE:
            if not self.is_odonato_online_fn():
                msg = "En este momento no tengo conexión con el servidor central Odonato, pero puedo seguir ayudándote localmente."
                state.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")
            state.awaiting_remote_confirmation = True
            if not state.last_user_query:
                state.last_user_query = clean_text
            suggestion = "¿Quieres que le consulte al servidor central Odonato para darte una respuesta más completa?"
            state.short_term.add_assistant(suggestion)
            return TurnResult(immediate_text=suggestion, source="local")

        # 2b. Memoria conversacional local (recuerdos explícitos, consultas pasadas y selección pendiente)
        recall_reply = await self.recall.handle_if_applicable(clean_text, session)
        if recall_reply is not None:
            state.short_term.add_assistant(recall_reply)
            return TurnResult(immediate_text=recall_reply, source="local")

        # 3. Respuesta determinista en 0 ms para hora, fecha, saludos y estado
        fast_reply = self.fast_path.try_respond(
            clean_text,
            user_name=user_name,
            is_odonato_online=self.is_odonato_online_fn(),
        )
        if fast_reply is not None:
            state.short_term.add_assistant(fast_reply)
            return TurnResult(immediate_text=fast_reply, source="local")

        # 4. Odonato directo cuando está en línea (si está habilitado), con respaldo automático en NPU local
        state.last_user_query = clean_text
        rl_hint = ""
        try:
            summary = await self.bridge.cache.get_feedback_summary(user_id=ctx.person_id, query=clean_text, limit=3)
            recent = summary.get("recent") or []
            if recent:
                liked = [f"'{r['query'][:30]}' -> '{r['response'][:50]}'" for r in recent if r["reward"] > 0]
                disliked = [f"'{r['query'][:30]}' -> '{r['response'][:50]}'" for r in recent if r["reward"] < 0]
                parts_rl = []
                if liked:
                    parts_rl.append("Valoradas bien: " + "; ".join(liked[:2]))
                if disliked:
                    parts_rl.append("Rechazadas (evitar estilo/error): " + "; ".join(disliked[:2]))
                if parts_rl:
                    rl_hint = "\nAprendizaje por reforzamiento: " + " | ".join(parts_rl)
        except Exception:
            pass
        req = self._build_ai_request(clean_text, system_prompt + rl_hint, ctx.person_id, state)
        remote_ai = getattr(self.remote_tasks, "remote_ai", None)
        if self.prefer_remote_when_online and self.is_odonato_online_fn() and remote_ai is not None:
            stream_fn = getattr(remote_ai, "generate_stream", None)
            if on_sentence is not None and callable(stream_fn):
                buf = ""
                parts: list[str] = []
                try:
                    stream_obj = stream_fn(req)
                    if hasattr(stream_obj, "__aiter__"):
                        async for chunk in stream_obj:
                            buf += chunk
                            while True:
                                sentence, buf = _pop_ready_sentence(buf)
                                if sentence is None:
                                    break
                                parts.append(sentence)
                                await on_sentence(sentence)
                        tail = buf.strip()
                        if tail:
                            parts.append(tail)
                            await on_sentence(tail)
                        remote_text = " ".join(parts).strip()
                        if remote_text:
                            state.short_term.add_assistant(remote_text)
                            await self.recall.save_turn_summary(session, clean_text, remote_text)
                            state.awaiting_response_feedback = False
                            return TurnResult(immediate_text=remote_text, source="odonato", ask_feedback=False)
                except Exception as exc:
                    if parts:
                        remote_text = " ".join(parts).strip()
                        state.short_term.add_assistant(remote_text)
                        state.awaiting_response_feedback = False
                        return TurnResult(immediate_text=remote_text, source="odonato", ask_feedback=False)
                    logger.warning(f"Odonato streaming no disponible ({exc}); intentando fallback")
            try:
                remote_resp = await asyncio.wait_for(remote_ai.generate(req), timeout=15.0)
                remote_text = (remote_resp.text or "").strip()
                if remote_text:
                    state.short_term.add_assistant(remote_text)
                    await self.recall.save_turn_summary(session, clean_text, remote_text)
                    state.awaiting_response_feedback = False
                    if on_sentence is not None:
                        await on_sentence(remote_text)
                    return TurnResult(immediate_text=remote_text, source="odonato", ask_feedback=False)
            except Exception as exc:
                logger.warning(f"Odonato no disponible en turno directo ({exc}); usando respaldo local NPU")
        if on_sentence is not None:
            buf = ""
            parts: list[str] = []
            async for chunk in self.local_ai.stream_with_fallback(req):
                buf += chunk
                while True:
                    sentence, buf = _pop_ready_sentence(buf)
                    if sentence is None:
                        break
                    parts.append(sentence)
                    await on_sentence(sentence)
            tail = buf.strip()
            if tail:
                parts.append(tail)
                await on_sentence(tail)
            full_text = " ".join(parts).strip()
            state.short_term.add_assistant(full_text)
            await self.recall.save_turn_summary(session, clean_text, full_text)
            state.awaiting_response_feedback = bool(full_text)
            return TurnResult(immediate_text=full_text, source="local", ask_feedback=bool(full_text))

        local_resp = await self.local_ai.generate_with_fallback(req)
        state.short_term.add_assistant(local_resp.text)
        await self.recall.save_turn_summary(session, clean_text, local_resp.text)
        state.awaiting_response_feedback = bool(local_resp.text)
        return TurnResult(immediate_text=local_resp.text, source="local", ask_feedback=bool(local_resp.text))
