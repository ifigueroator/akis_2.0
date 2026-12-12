"""Cliente seguro hacia Odonato (API HTTP + PostgreSQL sin modificar esquema)."""

from typing import Any, Dict, List, Optional, Sequence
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
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.db_dsn = db_dsn
        self.timeout_s = timeout_s
        self.client_ip = client_ip
        self.device_type = device_type
        self._http: Optional[httpx.AsyncClient] = None
        self._pool: Optional[asyncpg.Pool] = None

    async def start(self) -> None:
        if self._http is None:
            self._http = httpx.AsyncClient(base_url=self.api_url, timeout=self.timeout_s)
        if self.db_dsn and self._pool is None:
            self._pool = await asyncpg.create_pool(
                dsn=self.db_dsn,
                min_size=1,
                max_size=3,
                command_timeout=self.timeout_s,
            )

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

        return {
            "users": [dict(r) for r in user_rows],
            "user_face_encodings": [dict(r) for r in enc_rows],
        }

    async def send_outbox_event(self, event: Dict[str, Any]) -> None:
        """Entrega idempotente de eventos hacia odonato_db (sin alterar tablas)."""
        if self._pool is None:
            raise RuntimeError("Pool PostgreSQL de Odonato no inicializado")

        ev_type = event["event_type"]
        if ev_type != "biometric_access_log":
            return

        payload = event["payload"]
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

