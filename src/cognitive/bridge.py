"""CognitiveContextBridge: recupera perfil y memorias autorizadas sin fuga entre usuarios."""

from datetime import datetime, timedelta, timezone
import json
from typing import Any, Dict, List, Optional, Protocol, Sequence
from uuid import uuid4

from src.biometrics.session import ActiveSession
from src.core.errors import SecurityBoundaryError
from src.core.logging import get_logger
from src.interfaces.biometrics import IdentityState
from src.interfaces.odonato import CognitiveContext
from src.memory.cache_db import AkisCacheDB
from src.memory.outbox import LocalOutboxQueue

logger = get_logger("cognitive.bridge")


class CognitiveRemoteSource(Protocol):
    async def embed_text(self, text: str) -> List[float]: ...
    async def fetch_profile(self, person_id: str) -> Optional[Dict[str, Any]]: ...
    async def search_memories(
        self,
        person_id: str,
        query_embedding_1536: Sequence[float],
        *,
        top_k: int = 5,
        min_similarity: float = 0.35,
    ) -> List[Dict[str, Any]]: ...


def _parse_json_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    if not isinstance(raw, list):
        return []
    return [str(x) for x in raw if str(x).strip()]


class CognitiveContextBridge:
    """Resuelve perfil y memorias exclusivamente para la persona activa y autorizada."""

    def __init__(
        self,
        cache: AkisCacheDB,
        outbox: LocalOutboxQueue,
        remote: Optional[CognitiveRemoteSource] = None,
        top_k: int = 5,
        min_similarity: float = 0.35,
    ) -> None:
        self.cache = cache
        self.outbox = outbox
        self.remote = remote
        self.top_k = top_k
        self.min_similarity = min_similarity

    async def resolve_context(
        self,
        session: Optional[ActiveSession],
        query: str,
        *,
        use_remote_memory: bool = False,
    ) -> CognitiveContext:
        """Devuelve contexto cognitivo aislado por person_id; invitados reciben contexto neutro."""
        if (
            session is None
            or session.expires_at <= datetime.now(timezone.utc)
            or not session.person_id
            or session.state not in (IdentityState.KNOWN, IdentityState.AUTHENTICATED)
        ):
            return CognitiveContext(person_id="guest")

        person_id = session.person_id
        # Verificar vigencia en caché local (si fue revocado, no entregar contexto)
        role = await self.cache.get_user_role(person_id)
        if role is None:
            return CognitiveContext(person_id="guest")

        profile: Optional[Dict[str, Any]] = None
        memories: List[str] = []

        is_authenticated = session.state == IdentityState.AUTHENTICATED

        if use_remote_memory and self.remote is not None:
            try:
                profile = await self.remote.fetch_profile(person_id)
                if profile is not None and str(profile.get("user_id")) == person_id:
                    await self.cache.upsert_cognitive_profiles([profile])
                else:
                    profile = None
                if is_authenticated:
                    q_vec = await self.remote.embed_text(query)
                    mem_rows = await self.remote.search_memories(
                        person_id,
                        q_vec,
                        top_k=self.top_k,
                        min_similarity=self.min_similarity,
                    )
                    memories = [str(m["memory_text"]) for m in mem_rows if str(m.get("user_id")) == person_id]
            except Exception as exc:
                logger.warning(f"Fallo recuperando contexto remoto (usando caché local): {exc}")
                profile = None

        if profile is None:
            profile = await self.cache.get_cognitive_profile(person_id)

        if is_authenticated and not memories:
            memories = await self._search_local_memories(person_id, query)

        if session.expires_at <= datetime.now(timezone.utc) or await self.cache.get_user_role(person_id) is None:
            return CognitiveContext(person_id="guest")
        if profile is None:
            return CognitiveContext(person_id=person_id, memories=memories)
        if not is_authenticated:
            return CognitiveContext(person_id=person_id, preferred_tone=str(profile.get("preferred_tone") or "warm"), verbosity_level=int(profile.get("verbosity_level") or 2))

        return CognitiveContext(
            person_id=person_id,
            preferred_tone=str(profile.get("preferred_tone") or "warm"),
            verbosity_level=int(profile.get("verbosity_level") or 2),
            bio_summary=str(profile.get("bio_summary") or ""),
            facts=_parse_json_list(profile.get("facts")),
            negative_guidelines=_parse_json_list(profile.get("negative_guidelines")),
            memories=memories,
        )

    async def _search_local_memories(self, person_id: str, query: str) -> List[str]:
        rows = await self.cache.list_user_memories(person_id, limit=100)
        if not rows:
            return []
        terms = [t.lower() for t in query.split() if len(t) >= 3]
        if not terms:
            return [r["memory_text"] for r in rows[: self.top_k]]

        scored: List[tuple[int, str]] = []
        for r in rows:
            text = str(r["memory_text"])
            low = text.lower()
            hits = sum(1 for t in terms if t in low)
            if hits > 0:
                scored.append((hits, text))
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored:
            return [t for _, t in scored[: self.top_k]]
        return []

    async def record_memory(
        self,
        session: Optional[ActiveSession],
        memory_text: str,
        *,
        source: str = "akis_conversation",
        consent_granted: bool = False,
        auto_save: bool = False,
        retention_days: int = 365,
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[datetime] = None,
        memory_id: Optional[str] = None,
    ) -> str:
        """Guarda un recuerdo en SQLite local y lo encola en outbox en una transacción atómica."""
        if (
            session is None
            or session.expires_at <= datetime.now(timezone.utc)
            or not session.person_id
            or session.state != IdentityState.AUTHENTICATED
        ):
            raise SecurityBoundaryError("Registrar recuerdos requiere sesión AUTHENTICATED")

        role = await self.cache.get_user_role(session.person_id)
        if role is None:
            raise SecurityBoundaryError("Usuario no vigente para registrar recuerdos")

        profile = await self.cache.get_cognitive_profile(session.person_id)
        if profile and profile.get("is_learning_paused"):
            raise SecurityBoundaryError("Aprendizaje cognitivo pausado para este usuario")

        if auto_save:
            if not (profile and profile.get("auto_memory_consent")):
                raise SecurityBoundaryError("Preferencia de guardado automático no confirmada")
        elif not consent_granted:
            raise SecurityBoundaryError("No se puede almacenar recuerdo sin consentimiento explícito")

        now_ts = created_at or datetime.now(timezone.utc)
        if now_ts.tzinfo is None:
            now_ts = now_ts.replace(tzinfo=timezone.utc)
        expires_at = now_ts + timedelta(days=max(1, int(retention_days)))

        stable_id = memory_id or str((metadata or {}).get("memory_id") or f"mem-{uuid4().hex}")
        # Guardar únicamente los metadatos necesarios (sin texto crudo redundante ni datos sensibles)
        raw_meta = dict(metadata or {})
        meta: Dict[str, Any] = {
            "source": source,
            "consent_granted": True,
            "auto_save": bool(auto_save),
            "retention_days": int(retention_days),
            "expires_at": expires_at.isoformat(),
        }
        for key in ("kind", "topic", "summary", "session_id"):
            if key in raw_meta and raw_meta[key] is not None:
                meta[key] = raw_meta[key]

        clean_text = memory_text.strip()
        if not clean_text or len(clean_text) > 4000:
            raise ValueError("Recuerdo vacío o demasiado largo")
        return await self.cache.record_local_memory_with_outbox(
            memory_id=stable_id,
            user_id=session.person_id,
            memory_text=clean_text,
            metadata=meta,
            created_at=now_ts,
            expires_at=expires_at,
        )

    async def search_past_conversations(
        self,
        session: Optional[ActiveSession],
        *,
        start_utc: Optional[datetime] = None,
        end_utc: Optional[datetime] = None,
        topic: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Recupera conversaciones pasadas locales aisladas por person_id (solo AUTHENTICATED)."""
        if (
            session is None
            or session.expires_at <= datetime.now(timezone.utc)
            or not session.person_id
            or session.state != IdentityState.AUTHENTICATED
        ):
            return []
        role = await self.cache.get_user_role(session.person_id)
        if role is None:
            return []
        return await self.cache.search_memories_by_range(
            session.person_id,
            start_utc=start_utc,
            end_utc=end_utc,
            topic=topic,
            limit=limit,
        )

