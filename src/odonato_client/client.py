"""Cliente seguro hacia Odonato (API HTTP + PostgreSQL sin modificar esquema)."""

import json
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence
import uuid
import asyncpg
import httpx

from src.core.logging import get_logger

logger = get_logger("odonato_client.client")


class OdonatoBiometricClient:
    """Conector hacia Odonato (192.168.1.35) respetando odonato_db sin cambios DDL."""

    def __init__(
        self,
        api_url: str,
        db_dsn: str = "",
        timeout_s: float = 10.0,
        client_ip: str = "192.168.1.42",
        device_type: str = "radxa_rock_4d",
        embed_fn: Optional[Callable[[str], Awaitable[Sequence[float]]]] = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.db_dsn = db_dsn
        self.timeout_s = timeout_s
        self.client_ip = client_ip
        self.device_type = device_type
        self.embed_fn = embed_fn
        self._http: Optional[httpx.AsyncClient] = None
        self._pool: Optional[asyncpg.Pool] = None

    async def start(self) -> None:
        if self._http is None:
            self._http = httpx.AsyncClient(base_url=self.api_url, timeout=self.timeout_s, trust_env=False)
        if self.db_dsn and self._pool is None:
            try:
                self._pool = await asyncpg.create_pool(
                    dsn=self.db_dsn,
                    min_size=1,
                    max_size=3,
                    timeout=4.0,
                    command_timeout=self.timeout_s,
                )
            except Exception as exc:
                logger.warning(f"Odonato PostgreSQL no disponible al arranque (modo offline): {exc}")
                self._pool = None

    async def stop(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def api_health(self) -> bool:
        if self._http is None:
            return False
        try:
            resp = await self._http.get("/api/health")
            return resp.status_code == 200
        except Exception:
            return False

    async def match_face_remote(self, embedding_128: Sequence[float], threshold: float = 0.85) -> Optional[Dict[str, Any]]:
        """Consulta /api/auth/biometric/match en Odonato API."""
        if self._http is None or len(embedding_128) != 128:
            return None
        try:
            resp = await self._http.post(
                "/api/auth/biometric/match",
                json={"embedding": list(embedding_128), "threshold": threshold},
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            logger.warning(f"Fallo llamando /api/auth/biometric/match: {exc}")
        return None

    async def fetch_biometric_snapshot(self) -> Dict[str, List[Dict[str, Any]]]:
        """Lee users y user_face_encodings desde odonato_db (solo lectura)."""
        if self._pool is None:
            await self.start()
        if self._pool is None:
            raise RuntimeError("Pool PostgreSQL de Odonato no inicializado")

        async with self._pool.acquire() as conn:
            user_rows = await conn.fetch(
                """
                SELECT id::text AS id, display_name, role, is_active,
                       face_embedding::text AS face_embedding, updated_at
                FROM users
                ORDER BY updated_at ASC
                """
            )
            enc_rows = await conn.fetch(
                """
                SELECT ufe.id::text AS id, ufe.user_id::text AS user_id,
                       ufe.face_encoding::text AS face_encoding,
                       ufe.quality_score, ufe.source, ufe.created_at
                FROM user_face_encodings ufe
                JOIN users u ON u.id = ufe.user_id
                WHERE u.is_active = TRUE
                ORDER BY ufe.created_at ASC
                """
            )
            try:
                rem_rows = await conn.fetch(
                    """
                    SELECT r.id::text AS reminder_id, r.user_id::text AS user_id,
                           r.kind, r.title, r.dosage_note, r.scheduled_hhmm, r.is_active
                    FROM reminders r
                    JOIN users u ON u.id = r.user_id
                    WHERE r.is_active = TRUE AND u.is_active = TRUE
                    ORDER BY r.scheduled_hhmm ASC
                    """
                )
            except Exception:
                rem_rows = None

            try:
                profile_rows = await conn.fetch(
                    """
                    SELECT p.user_id::text AS user_id, p.bio_summary, p.preferred_tone,
                           p.verbosity_level, p.facts, p.negative_guidelines,
                           p.is_learning_paused, p.auto_memory_consent, p.updated_at
                    FROM user_cognitive_profiles p
                    JOIN users u ON u.id = p.user_id
                    WHERE u.is_active = TRUE
                    """
                )
            except Exception as exc:
                logger.warning("Perfil cognitivo no disponible: %s", type(exc).__name__)
                profile_rows = None

        return {
            "profiles": [dict(r) for r in profile_rows] if profile_rows is not None else None,
            "users": [dict(r) for r in user_rows],
            "user_face_encodings": [dict(r) for r in enc_rows],
            "reminders": [dict(r) for r in rem_rows] if rem_rows is not None else None,
        }

    @staticmethod
    def _stable_uuid(raw_id: str) -> str:
        try:
            return str(uuid.UUID(str(raw_id)))
        except ValueError:
            return str(uuid.uuid5(uuid.NAMESPACE_URL, f"akis:{raw_id}"))

    async def send_outbox_event(self, event: Dict[str, Any]) -> bool:
        """Entrega idempotente de eventos hacia odonato_db (retorna False si el contrato no lo soporta)."""
        if self._pool is None:
            await self.start()
        if self._pool is None:
            raise RuntimeError("Pool PostgreSQL de Odonato no inicializado")

        ev_type = event["event_type"]
        payload = event["payload"]

        if ev_type == "robot_memory":
            if self.embed_fn is None:
                logger.info("Evento Outbox 'robot_memory' retenido: contrato Odonato sin escritura remota habilitada")
                return False
            user_id = str(payload.get("user_id") or event.get("person_id") or "")
            memory_text = str(payload.get("memory_text") or "").strip()
            meta = payload.get("metadata") or {}
            if not user_id or not memory_text or event.get("person_id") != user_id or meta.get("consent_granted") is not True:
                return False
            try:
                if datetime.fromisoformat(payload["expires_at"]) <= datetime.now(timezone.utc):
                    return False
            except (KeyError, ValueError, TypeError):
                return False
            mem_uuid = self._stable_uuid(str(payload.get("id") or event["event_id"]))
            meta_json = json.dumps(payload.get("metadata") or {}, ensure_ascii=False)
            auto_save = bool((payload.get("metadata") or {}).get("auto_save"))
            async with self._pool.acquire() as conn:
                paused = await conn.fetchval(
                    """
                    SELECT COALESCE(p.is_learning_paused, FALSE) OR ($2::boolean AND NOT COALESCE(p.auto_memory_consent, FALSE))
                    FROM users u
                    LEFT JOIN user_cognitive_profiles p ON p.user_id = u.id
                    WHERE u.id = $1::uuid AND u.is_active = TRUE
                    """,
                    user_id, auto_save,
                )
                if paused is None or paused is True:
                    logger.info(f"Evento 'robot_memory' omitido en Odonato (usuario inactivo o pausado): {user_id}")
                    return False
                vec = await self.embed_fn(memory_text)
                from src.cognitive.odonato_memory import normalize_1536
                vec_str = "[" + ",".join(str(x) for x in normalize_1536(vec)) + "]"
                result = await conn.execute(
                    """
                    INSERT INTO robot_memories (id, user_id, memory_text, embedding, metadata)
                    SELECT $1::uuid, $2::uuid, $3, $4::vector, $5::jsonb
                    FROM users u LEFT JOIN user_cognitive_profiles p ON p.user_id = u.id
                    WHERE u.id = $2::uuid AND u.is_active = TRUE
                      AND NOT COALESCE(p.is_learning_paused, FALSE)
                      AND (NOT $6::boolean OR COALESCE(p.auto_memory_consent, FALSE))
                    ON CONFLICT (id) DO NOTHING
                    """,
                    mem_uuid,
                    user_id,
                    memory_text,
                    vec_str,
                    meta_json, auto_save,
                )
                if result == "INSERT 0 0":
                    return bool(await conn.fetchval("SELECT EXISTS (SELECT 1 FROM robot_memories WHERE id=$1::uuid AND user_id=$2::uuid)", mem_uuid, user_id))
            return True

        if ev_type != "biometric_access_log":
            logger.info(f"Evento Outbox '{ev_type}' retenido: contrato Odonato sin escritura remota habilitada")
            return False

        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO biometric_access_logs (
                    id, user_id, status, confidence_score, client_ip, device_type, liveness_verified
                ) VALUES ($1::uuid, $2::uuid, $3, $4, $5, $6, $7)
                ON CONFLICT (id) DO NOTHING
                """,
                event["event_id"],
                payload.get("person_id"),
                str(payload.get("status", "UNKNOWN")),
                float(payload.get("score", 0.0)),
                payload.get("client_ip", self.client_ip),
                payload.get("device_type", self.device_type),
                bool(payload.get("liveness_verified") is True),
            )
        return True

