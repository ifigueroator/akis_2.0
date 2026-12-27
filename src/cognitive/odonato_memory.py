"""Cliente cognitivo y de memoria semántica 1536D hacia Odonato (sin alterar odonato_db)."""

from typing import Any, Dict, List, Optional, Sequence
from datetime import datetime, timezone
import json
import asyncpg
import httpx
import numpy as np

from src.core.logging import get_logger

logger = get_logger("cognitive.odonato_memory")


def _memory_is_current(row: Dict[str, Any]) -> bool:
    meta = row.get("metadata") or {}
    try:
        if isinstance(meta, str):
            meta = json.loads(meta)
        expires = meta.get("expires_at")
        return not expires or datetime.fromisoformat(expires) > datetime.now(timezone.utc)
    except (ValueError, TypeError, AttributeError):
        return False


def normalize_1536(vec: Sequence[float], expected_dim: int = 1536) -> List[float]:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape != (expected_dim,):
        raise ValueError(f"Dimensión semántica inválida: {arr.shape} != ({expected_dim},)")
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(arr).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Vector semántico nulo")
    return (arr / norm).tolist()


class OdonatoCognitiveClient:
    """Consulta perfiles cognitivos y memorias semánticas 1536D en Odonato por person_id."""

    def __init__(
        self,
        ollama_url: str = "http://192.168.1.35:11434",
        embedding_model: str = "qwen3-embedding:4b",
        embedding_dim: int = 1536,
        db_dsn: str = "",
        timeout_s: float = 12.0,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.db_dsn = db_dsn
        self.timeout_s = timeout_s
        self._http: Optional[httpx.AsyncClient] = None
        self._pool: Optional[asyncpg.Pool] = None

    async def start(self) -> None:
        if self._http is None:
            self._http = httpx.AsyncClient(base_url=self.ollama_url, timeout=self.timeout_s, trust_env=False)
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
                logger.warning(f"Odonato Cognitive DB no disponible al arranque (modo offline): {exc}")
                self._pool = None

    async def stop(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def embed_text(self, text: str) -> List[float]:
        """Genera embedding semántico de 1536 dimensiones vía /api/embed (Matryoshka)."""
        if self._http is None:
            await self.start()
        assert self._http is not None
        resp = await self._http.post(
            "/api/embed",
            json={
                "model": self.embedding_model,
                "input": text,
                "dimensions": self.embedding_dim,
            },
        )
        if resp.status_code == 404:
            resp = await self._http.post(
                "/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
            )
            resp.raise_for_status()
            raw = resp.json().get("embedding") or []
            if len(raw) > self.embedding_dim:
                raw = raw[: self.embedding_dim]
            return normalize_1536(raw, expected_dim=self.embedding_dim)

        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings") or []
        raw = embeddings[0] if embeddings else []
        if len(raw) > self.embedding_dim:
            raw = raw[: self.embedding_dim]
        return normalize_1536(raw, expected_dim=self.embedding_dim)

    async def fetch_profile(self, person_id: str) -> Optional[Dict[str, Any]]:
        if self._pool is None:
            await self.start()
        if self._pool is None:
            raise RuntimeError("Pool PostgreSQL de Odonato no inicializado")
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT p.user_id::text AS user_id, p.bio_summary, p.preferred_tone,
                       p.verbosity_level, p.facts, p.negative_guidelines,
                       p.is_learning_paused, p.auto_memory_consent, p.updated_at
                FROM user_cognitive_profiles p
                JOIN users u ON u.id = p.user_id
                WHERE p.user_id = $1::uuid AND u.is_active = TRUE
                """,
                person_id,
            )
            return dict(row) if row else None

    async def search_memories(
        self,
        person_id: str,
        query_embedding_1536: Sequence[float],
        *,
        top_k: int = 5,
        min_similarity: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Búsqueda semántica pgvector filtrada estrictamente por user_id."""
        if self._pool is None:
            await self.start()
        if self._pool is None:
            raise RuntimeError("Pool PostgreSQL de Odonato no inicializado")
        vec_str = "[" + ",".join(str(float(x)) for x in query_embedding_1536) + "]"
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT m.id::text AS id, m.user_id::text AS user_id, m.memory_text,
                       m.metadata, m.created_at,
                       1 - (m.embedding <=> $2::vector) AS similarity
                FROM robot_memories m
                JOIN users u ON u.id = m.user_id
                WHERE m.user_id = $1::uuid
                  AND u.is_active = TRUE
                  AND m.embedding IS NOT NULL
                  AND (1 - (m.embedding <=> $2::vector)) >= $3
                ORDER BY m.embedding <=> $2::vector ASC
                LIMIT $4
                """,
                person_id,
                vec_str,
                min_similarity,
                top_k,
            )
            return [dict(r) for r in rows if _memory_is_current(dict(r))]

    async def fetch_recent_memories(self, person_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        if self._pool is None:
            await self.start()
        if self._pool is None:
            raise RuntimeError("Pool PostgreSQL de Odonato no inicializado")
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT m.id::text AS id, m.user_id::text AS user_id, m.memory_text,
                       m.embedding::text AS embedding, m.metadata, m.created_at
                FROM robot_memories m
                JOIN users u ON u.id = m.user_id
                WHERE m.user_id = $1::uuid AND u.is_active = TRUE
                ORDER BY m.created_at DESC
                LIMIT $2
                """,
                person_id,
                limit,
            )
            return [dict(r) for r in rows if _memory_is_current(dict(r))]
