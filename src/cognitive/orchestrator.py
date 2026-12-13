"""Orquestador local-first con sugerencia y confirmación del usuario para Odonato."""

from dataclasses import dataclass
import re
from typing import Awaitable, Callable, Optional

from src.ai_local.service import LocalAIService
from src.biometrics.session import ActiveSession
from src.interfaces.ai import AIRequest

from .bridge import CognitiveContextBridge
from .context_builder import ContextBuilder
from .conversation_memory import ShortTermMemory
from .fast_path import FastPathResponder
from .recall import ConversationRecallManager
from .remote_tasks import RemoteTaskManager
from .router import QueryRouter, RouteTarget

_CONFIRM_RE = re.compile(
    r"^\s*(s[ií]|c|se|claro|por\s+favor|dale|ok|bueno|cons[uú]ltalo|hazlo|adelante|est[aá]\s+bien|perfecto|correcto|bien)\b",
    re.IGNORECASE,
)
_DECLINE_RE = re.compile(
    r"^\s*(no|no\s+gracias|est[aá]\s+mal|mal|incorrecto|no\s+est[aá]\s+bien|deja|olv[ií]dalo)\b",
    re.IGNORECASE,
)
_LEADING_WAKE_RE = re.compile(r"^\s*(?:robot\w*|robod|robop|robote|rebote|akis)[\s,.:;-]*", re.IGNORECASE)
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
    ) -> None:
        self.router = router
        self.local_ai = local_ai
        self.bridge = cognitive_bridge
        self.remote_tasks = remote_tasks
        self.context_builder = context_builder or ContextBuilder()
        self.short_term = short_term or ShortTermMemory()
        self.is_odonato_online_fn = is_odonato_online_fn or (lambda: True)
        self.fast_path = fast_path or FastPathResponder()
        self.recall = recall or ConversationRecallManager(cognitive_bridge)

        self.last_user_query: Optional[str] = None
        self.awaiting_remote_confirmation: bool = False
        self.awaiting_response_feedback: bool = False

    def clear_pending_feedback(self) -> None:
        self.awaiting_response_feedback = False

    def _build_ai_request(self, prompt_text: str, system_prompt: str, person_id: str) -> AIRequest:
        history = self.short_term.as_messages()
        recent = history[-4:-1]
        is_short_followup = len(prompt_text.split()) <= 6
        if recent and is_short_followup:
            ctx_lines = "\n".join(f"- {m['content']}" for m in recent)
            enriched = f"Contexto reciente:\n{ctx_lines}\n\nPregunta actual: {prompt_text}"
        else:
            enriched = prompt_text
        return AIRequest(prompt=enriched, system_prompt=system_prompt, person_id=person_id)

    async def _submit_remote(self, query_text: str, system_prompt: str, person_id: str) -> TurnResult:
        if not self.is_odonato_online_fn():
            msg = "En este momento no tengo conexión con el servidor central Odonato, pero puedo seguir ayudándote localmente."
            self.short_term.add_assistant(msg)
            return TurnResult(immediate_text=msg, source="local")

        req = self._build_ai_request(query_text, system_prompt, person_id)
        try:
            task_id = await self.remote_tasks.submit(req)
            ack = "Perfecto, voy a consultar al servidor central Odonato y te aviso en cuanto tenga la respuesta."
            self.short_term.add_assistant(ack)
            return TurnResult(immediate_text=ack, source="delegated_async", remote_task_id=task_id)
        except Exception:
            msg = "No pude enviar la consulta al servidor central Odonato en este momento."
            self.short_term.add_assistant(msg)
            return TurnResult(immediate_text=msg, source="local")

    async def handle_user_turn(
        self,
        text: str,
        session: Optional[ActiveSession],
        *,
        on_sentence: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> TurnResult:
        clean_text = _LEADING_WAKE_RE.sub("", text).strip() or text.strip()
        self.short_term.add_user(clean_text)
        decision = self.router.classify(clean_text)
        use_remote_mem = decision.target == RouteTarget.REMOTE_ASYNC or self.awaiting_remote_confirmation
        ctx = await self.bridge.resolve_context(session, clean_text, use_remote_memory=use_remote_mem)
        user_name = session.display_name if session else "Usuario"
        system_prompt = self.context_builder.build_system_prompt(ctx, user_name=user_name)

        # 1. Si estábamos esperando confirmación para consultar a Odonato
        if self.awaiting_remote_confirmation:
            self.awaiting_remote_confirmation = False
            if _CONFIRM_RE.search(clean_text):
                topic = self.last_user_query or clean_text
                return await self._submit_remote(topic, system_prompt, ctx.person_id)
            if _DECLINE_RE.search(clean_text):
                msg = "De acuerdo, nos quedamos con la respuesta local. Avísame si necesitas algo más."
                self.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")

        # 1b. Si estábamos esperando feedback sobre la respuesta anterior
        if self.awaiting_response_feedback:
            self.awaiting_response_feedback = False
            if _CONFIRM_RE.search(clean_text):
                msg = "Perfecto, quedo atento a tu próxima pregunta."
                self.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")
            if _DECLINE_RE.search(clean_text):
                if not self.is_odonato_online_fn():
                    msg = "En este momento no tengo conexión con Odonato para buscar más información."
                    self.short_term.add_assistant(msg)
                    return TurnResult(immediate_text=msg, source="local")
                self.awaiting_remote_confirmation = True
                msg = "¿Quieres que busque más información en Odonato?"
                self.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")

        # 2. Clasificación del turno actual
        if decision.target == RouteTarget.REMOTE_ASYNC:
            return await self._submit_remote(clean_text, system_prompt, ctx.person_id)

        if decision.target == RouteTarget.SUGGEST_REMOTE:
            if not self.is_odonato_online_fn():
                msg = "En este momento no tengo conexión con el servidor central Odonato, pero puedo seguir ayudándote localmente."
                self.short_term.add_assistant(msg)
                return TurnResult(immediate_text=msg, source="local")
            self.awaiting_remote_confirmation = True
            if not self.last_user_query:
                self.last_user_query = clean_text
            suggestion = "¿Quieres que le consulte al servidor central Odonato para darte una respuesta más completa?"
            self.short_term.add_assistant(suggestion)
            return TurnResult(immediate_text=suggestion, source="local")

        # 2b. Memoria conversacional local (recuerdos explícitos, consultas pasadas y selección pendiente)
        recall_reply = await self.recall.handle_if_applicable(clean_text, session)
        if recall_reply is not None:
            self.short_term.add_assistant(recall_reply)
            return TurnResult(immediate_text=recall_reply, source="local")

        # 3. Respuesta determinista en 0 ms para hora, fecha, saludos y estado
        fast_reply = self.fast_path.try_respond(
            clean_text,
            user_name=user_name,
            is_odonato_online=self.is_odonato_online_fn(),
        )
        if fast_reply is not None:
            self.short_term.add_assistant(fast_reply)
            return TurnResult(immediate_text=fast_reply, source="local")

        # 4. Por defecto: siempre usar los modelos locales en la Radxa (con streaming si hay callback)
        self.last_user_query = clean_text
        req = self._build_ai_request(clean_text, system_prompt, ctx.person_id)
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
            self.short_term.add_assistant(full_text)
            await self.recall.save_turn_summary(session, clean_text, full_text)
            self.awaiting_response_feedback = bool(full_text)
            return TurnResult(immediate_text=full_text, source="local", ask_feedback=bool(full_text))

        local_resp = await self.local_ai.generate_with_fallback(req)
        self.short_term.add_assistant(local_resp.text)
        await self.recall.save_turn_summary(session, clean_text, local_resp.text)
        self.awaiting_response_feedback = bool(local_resp.text)
        return TurnResult(immediate_text=local_resp.text, source="local", ask_feedback=bool(local_resp.text))
