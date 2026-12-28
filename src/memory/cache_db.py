"""Caché local reconstruible akis_cache.db (SQLite) para operación online/offline."""

from datetime import datetime, timedelta, timezone
import json
import asyncio
import math
import os
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import uuid
import aiosqlite

from src.biometrics.models import (
    FACE_API_PREPROC_VERSION,
    FACE_API_SPEC_ID,
    FACE_API_SPEC_VERSION,
    EmbeddingSpec,
    StoredIdentity,
)
from src.core.logging import get_logger

logger = get_logger("memory.cache_db")

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    face_embedding TEXT,
    model_id TEXT NOT NULL DEFAULT 'vladmandic-face-api',
    model_version TEXT NOT NULL DEFAULT '1.7.15',
    preprocessing_version TEXT NOT NULL DEFAULT 'rgb-crop-v1',
    updated_at TEXT,
    synced_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_face_encodings (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    face_encoding TEXT NOT NULL,
    quality_score REAL,
    source TEXT,
    model_id TEXT NOT NULL DEFAULT 'vladmandic-face-api',
    model_version TEXT NOT NULL DEFAULT '1.7.15',
    preprocessing_version TEXT NOT NULL DEFAULT 'rgb-crop-v1',
    created_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS outbox_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    person_id TEXT,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', -- pending | synced | failed
    retry_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    synced_at TEXT
);

CREATE TABLE IF NOT EXISTS sync_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_cognitive_profiles (
    user_id TEXT PRIMARY KEY,
    bio_summary TEXT NOT NULL DEFAULT '',
    preferred_tone TEXT NOT NULL DEFAULT 'warm',
    verbosity_level INTEGER NOT NULL DEFAULT 2,
    facts TEXT NOT NULL DEFAULT '[]',
    negative_guidelines TEXT NOT NULL DEFAULT '[]',
    is_learning_paused INTEGER NOT NULL DEFAULT 0,
    auto_memory_consent INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS robot_memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    memory_text TEXT NOT NULL,
    embedding_1536 TEXT, -- Separado de los descriptores faciales 128D
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT,
    expires_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS local_reminders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL, -- 'medication' | 'appointment' | 'activity'
    title TEXT NOT NULL,
    dosage_note TEXT NOT NULL DEFAULT '', -- Informativo, inmutable por el robot
    scheduled_hhmm TEXT NOT NULL, -- HH:MM hora local
    last_triggered_date TEXT, -- YYYY-MM-DD para evitar duplicados diarios
    is_active INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alert_audit_log (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    alert_type TEXT NOT NULL,
    status TEXT NOT NULL, -- 'verifying' | 'cancelled_by_user' | 'escalated'
    verification_attempts INTEGER NOT NULL DEFAULT 0,
    notified_contacts TEXT NOT NULL DEFAULT '[]',
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS response_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    query_text TEXT NOT NULL,
    response_text TEXT NOT NULL,
    source TEXT NOT NULL,
    reward INTEGER NOT NULL,
    image_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_vector_text(raw: Any, expected_dim: int = 128) -> Optional[List[float]]:
    """Convierte vector(128) de PostgreSQL ('[0.1, ...]') o lista a floats validados."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if not text.startswith("["):
            text = f"[{text}]"
        try:
            vec = json.loads(text)
        except (ValueError, TypeError):
            return None
    elif isinstance(raw, (list, tuple)):
        vec = list(raw)
    else:
        return None
    if not isinstance(vec, list) or len(vec) != expected_dim:
        return None
    try:
        result = [float(x) for x in vec]
    except (TypeError, ValueError, OverflowError):
        return None
    return result if all(math.isfinite(x) for x in result) and any(x != 0 for x in result) else None


def cache_operation(*, write: bool = False):
    """Serializa operaciones SQLite; una escritura externa equivale a una transacción."""
    def decorate(fn):
        @wraps(fn)
        async def wrapped(self, *args, **kwargs):
            cache = self if isinstance(self, AkisCacheDB) else self.cache
            task = asyncio.current_task()
            if cache._owner is task:
                return await fn(self, *args, **kwargs)
            async with cache._lock:
                cache._owner = task
                conn = cache._require_conn()
                try:
                    if write:
                        await conn.execute("BEGIN IMMEDIATE")
                    result = await fn(self, *args, **kwargs)
                    if write:
                        await conn.commit()
                    return result
                except BaseException:
                    if write:
                        await conn.rollback()
                    raise
                finally:
                    cache._owner = None
        return wrapped
    return decorate


class AkisCacheDB:
    """Almacén SQLite reconstruible desde Odonato con caducidad de permisos offline."""

    def __init__(self, db_path: Path | str = Path("data/akis_cache.db"), offline_ttl_s: int = 86400) -> None:
        self.db_path = Path(db_path)
        self.offline_ttl_s = offline_ttl_s
        self.conn: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()
        self._owner = None

    async def initialize(self) -> None:
        if self.conn is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # La caché contiene datos biométricos y de salud. No se crea con permisos globales.
        if str(self.db_path) != ":memory:":
            fd = os.open(self.db_path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
            os.chmod(self.db_path, 0o600)
        self.conn = await aiosqlite.connect(str(self.db_path))
        self.conn.row_factory = aiosqlite.Row
        await self.conn.executescript(SCHEMA_SQL)
        await self._ensure_column("robot_memories", "expires_at", "TEXT")
        await self._ensure_column("user_cognitive_profiles", "auto_memory_consent", "INTEGER NOT NULL DEFAULT 0")
        await self._ensure_column("local_reminders", "delivery_attempts", "INTEGER NOT NULL DEFAULT 0")
        await self._ensure_column("local_reminders", "last_error", "TEXT")
        await self._ensure_column("local_reminders", "last_attempt_date", "TEXT")
        await self._ensure_column("response_feedback", "image_path", "TEXT NOT NULL DEFAULT ''")
        await self.conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_enc_user ON user_face_encodings(user_id);
            CREATE INDEX IF NOT EXISTS idx_mem_user_date ON robot_memories(user_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_outbox_pending ON outbox_events(status, created_at);
            CREATE INDEX IF NOT EXISTS idx_reminder_user ON local_reminders(user_id);
        """)
        await self.conn.commit()
        logger.info(f"AkisCacheDB inicializada en {self.db_path}")

    async def _ensure_column(self, table: str, column: str, definition: str) -> None:
        conn = self._require_conn()
        cur = await conn.execute(f"PRAGMA table_info({table})")
        cols = {str(r["name"]) for r in await cur.fetchall()}
        if column not in cols:
            await conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    async def close(self) -> None:
        if self.conn is not None:
            await self.conn.close()
            self.conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self.conn is None:
            raise RuntimeError("AkisCacheDB no inicializada")
        return self.conn

    @cache_operation(write=True)
    async def upsert_users(self, users: Sequence[Dict[str, Any]]) -> int:
        conn = self._require_conn()
        now = _utc_now()
        now_iso = now.isoformat()
        exp_iso = (now + timedelta(seconds=self.offline_ttl_s)).isoformat()
        count = 0

        for u in users:
            emb = parse_vector_text(u.get("face_embedding"))
            emb_json = json.dumps(emb) if emb is not None else None
            is_active = 1 if u.get("is_active", True) else 0
            await conn.execute(
                """
                INSERT INTO users (
                    id, display_name, role, is_active, face_embedding,
                    model_id, model_version, preprocessing_version,
                    updated_at, synced_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    display_name = excluded.display_name,
                    role = excluded.role,
                    is_active = excluded.is_active,
                    face_embedding = excluded.face_embedding,
                    model_id = excluded.model_id,
                    model_version = excluded.model_version,
                    preprocessing_version = excluded.preprocessing_version,
                    updated_at = excluded.updated_at,
                    synced_at = excluded.synced_at,
                    expires_at = excluded.expires_at
                """,
                (
                    str(u["id"]),
                    str(u["display_name"]),
                    str(u.get("role", "user")),
                    is_active,
                    emb_json,
                    str(u.get("model_id") or FACE_API_SPEC_ID),
                    str(u.get("model_version") or FACE_API_SPEC_VERSION),
                    str(u.get("preprocessing_version") or FACE_API_PREPROC_VERSION),
                    str(u["updated_at"]) if u.get("updated_at") else None,
                    now_iso,
                    exp_iso,
                ),
            )
            count += 1
        return count

    @cache_operation(write=True)
    async def upsert_face_encodings(self, encodings: Sequence[Dict[str, Any]]) -> int:
        conn = self._require_conn()
        count = 0
        for item in encodings:
            vec = parse_vector_text(item.get("face_encoding"))
            if vec is None:
                continue
            await conn.execute(
                """
                INSERT INTO user_face_encodings (
                    id, user_id, face_encoding, quality_score, source,
                    model_id, model_version, preprocessing_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    face_encoding = excluded.face_encoding,
                    quality_score = excluded.quality_score,
                    source = excluded.source,
                    user_id = excluded.user_id,
                    model_id = excluded.model_id,
                    model_version = excluded.model_version,
                    preprocessing_version = excluded.preprocessing_version
                """,
                (
                    str(item["id"]),
                    str(item["user_id"]),
                    json.dumps(vec),
                    item.get("quality_score"),
                    item.get("source"),
                    str(item.get("model_id") or FACE_API_SPEC_ID),
                    str(item.get("model_version") or FACE_API_SPEC_VERSION),
                    str(item.get("preprocessing_version") or FACE_API_PREPROC_VERSION),
                    str(item["created_at"]) if item.get("created_at") else None,
                ),
            )
            count += 1
        return count

    @cache_operation(write=True)
    async def purge_revoked_and_missing(self, active_user_ids: Sequence[str]) -> int:
        """Elimina de la caché local usuarios revocados (is_active=0) o borrados en Odonato."""
        conn = self._require_conn()
        active_set = {str(uid) for uid in active_user_ids}
        cursor = await conn.execute("SELECT id, is_active FROM users")
        rows = await cursor.fetchall()
        to_delete = [
            r["id"]
            for r in rows
            if not str(r["id"]).startswith("local-") and (r["id"] not in active_set or r["is_active"] == 0)
        ]
        if not to_delete:
            return 0
        placeholders = ",".join("?" for _ in to_delete)
        await conn.execute(f"DELETE FROM outbox_events WHERE event_type = 'robot_memory' AND person_id IN ({placeholders})", to_delete)
        await conn.execute(f"DELETE FROM users WHERE id IN ({placeholders})", to_delete)
        return len(to_delete)

    @cache_operation(write=True)
    async def apply_biometric_snapshot(self, payload: Dict[str, Any]) -> tuple[int, int, int]:
        if not isinstance(payload.get("users"), list) or not isinstance(payload.get("user_face_encodings"), list):
            raise ValueError("Snapshot biométrico incompleto")
        users = payload["users"]
        active_ids = [str(u["id"]) for u in users if u.get("is_active", True)]
        count = await self.upsert_users(users)
        purged = await self.purge_revoked_and_missing(active_ids)
        conn = self._require_conn()
        await conn.execute("DELETE FROM user_face_encodings WHERE user_id NOT LIKE 'local-%'")
        encodings = [e for e in payload["user_face_encodings"] if str(e.get("user_id")) in active_ids]
        if isinstance(payload.get("profiles"), list):
            await conn.execute("DELETE FROM user_cognitive_profiles")
            await self.upsert_cognitive_profiles([p for p in payload["profiles"] if str(p.get("user_id")) in active_ids])
        elif "profiles" in payload:
            await conn.execute("UPDATE user_cognitive_profiles SET auto_memory_consent = 0")
        return count, await self.upsert_face_encodings(encodings), purged

    @cache_operation(write=True)
    async def rebuild_from_snapshot(self, payload: Dict[str, Any]) -> None:
        """Reconstruye tablas biométricas desde Odonato preservando recuerdos y recordatorios vigentes."""
        await self.apply_biometric_snapshot(payload)
        await self.set_meta("last_rebuild_at", _utc_now().isoformat())

    @cache_operation()
    async def load_active_gallery(self, *, now: Optional[datetime] = None) -> List[StoredIdentity]:
        """Carga identidades activas y no caducadas para reconocimiento local."""
        conn = self._require_conn()
        ref_now = (now or _utc_now()).isoformat()
        gallery: List[StoredIdentity] = []

        # 1. Múltiples encodings en user_face_encodings
        cur = await conn.execute(
            """
            SELECT ufe.user_id, ufe.face_encoding, ufe.model_id, ufe.model_version, ufe.preprocessing_version,
                   u.display_name
            FROM user_face_encodings ufe
            JOIN users u ON u.id = ufe.user_id
            WHERE u.is_active = 1 AND u.expires_at > ?
            """,
            (ref_now,),
        )
        for r in await cur.fetchall():
            vec = json.loads(r["face_encoding"])
            gallery.append(
                StoredIdentity(
                    person_id=r["user_id"],
                    display_name=r["display_name"],
                    embedding=tuple(float(x) for x in vec),
                    spec=EmbeddingSpec(
                        model_id=r["model_id"],
                        model_version=r["model_version"],
                        preprocessing_version=r["preprocessing_version"],
                        dimension=len(vec),
                    ),
                    is_active=True,
                )
            )

        # 2. Vector principal users.face_embedding
        cur2 = await conn.execute(
            """
            SELECT id, display_name, face_embedding, model_id, model_version, preprocessing_version
            FROM users
            WHERE is_active = 1 AND expires_at > ? AND face_embedding IS NOT NULL
            """,
            (ref_now,),
        )
        for r in await cur2.fetchall():
            vec = json.loads(r["face_embedding"])
            gallery.append(
                StoredIdentity(
                    person_id=r["id"],
                    display_name=r["display_name"],
                    embedding=tuple(float(x) for x in vec),
                    spec=EmbeddingSpec(
                        model_id=r["model_id"],
                        model_version=r["model_version"],
                        preprocessing_version=r["preprocessing_version"],
                        dimension=len(vec),
                    ),
                    is_active=True,
                )
            )

        return gallery

    @cache_operation()
    async def get_user_role(self, person_id: str, *, now: Optional[datetime] = None) -> Optional[str]:
        conn = self._require_conn()
        ref_now = (now or _utc_now()).isoformat()
        cur = await conn.execute(
            "SELECT role FROM users WHERE id = ? AND is_active = 1 AND expires_at > ?",
            (person_id, ref_now),
        )
        row = await cur.fetchone()
        return str(row["role"]) if row else None

    @cache_operation(write=True)
    async def set_meta(self, key: str, value: str) -> None:
        conn = self._require_conn()
        await conn.execute(
            "INSERT INTO sync_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    @cache_operation()
    async def get_meta(self, key: str) -> Optional[str]:
        conn = self._require_conn()
        cur = await conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,))
        row = await cur.fetchone()
        return str(row["value"]) if row else None

    @cache_operation(write=True)
    async def upsert_cognitive_profiles(self, profiles: Sequence[Dict[str, Any]]) -> int:
        conn = self._require_conn()
        count = 0
        for p in profiles:
            facts = p.get("facts") or []
            neg = p.get("negative_guidelines") or []
            facts_json = facts if isinstance(facts, str) else json.dumps(facts, ensure_ascii=False)
            neg_json = neg if isinstance(neg, str) else json.dumps(neg, ensure_ascii=False)
            await conn.execute(
                """
                INSERT INTO user_cognitive_profiles (
                    user_id, bio_summary, preferred_tone, verbosity_level,
                    facts, negative_guidelines, is_learning_paused, auto_memory_consent, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    bio_summary = excluded.bio_summary,
                    preferred_tone = excluded.preferred_tone,
                    verbosity_level = excluded.verbosity_level,
                    facts = excluded.facts,
                    negative_guidelines = excluded.negative_guidelines,
                    is_learning_paused = excluded.is_learning_paused,
                    auto_memory_consent = excluded.auto_memory_consent,
                    updated_at = excluded.updated_at
                """,
                (
                    str(p["user_id"]),
                    str(p.get("bio_summary") or ""),
                    str(p.get("preferred_tone") or "warm"),
                    int(p.get("verbosity_level") or 2),
                    facts_json,
                    neg_json,
                    1 if p.get("is_learning_paused") else 0,
                    1 if p.get("auto_memory_consent") else 0,
                    str(p["updated_at"]) if p.get("updated_at") else None,
                ),
            )
            count += 1
        return count

    @cache_operation(write=True)
    async def upsert_robot_memories(self, memories: Sequence[Dict[str, Any]], expected_dim: int = 1536) -> int:
        conn = self._require_conn()
        count = 0
        for m in memories:
            emb = parse_vector_text(m.get("embedding"), expected_dim=expected_dim)
            emb_json = json.dumps(emb) if emb is not None else None
            meta = m.get("metadata") or {}
            meta_json = meta if isinstance(meta, str) else json.dumps(meta, ensure_ascii=False)
            await conn.execute(
                """
                INSERT INTO robot_memories (
                    id, user_id, memory_text, embedding_1536, metadata, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    memory_text = excluded.memory_text,
                    embedding_1536 = excluded.embedding_1536,
                    metadata = excluded.metadata
                WHERE robot_memories.user_id = excluded.user_id
                """,
                (
                    str(m["id"]),
                    str(m["user_id"]),
                    str(m["memory_text"]),
                    emb_json,
                    meta_json,
                    str(m["created_at"]) if m.get("created_at") else None,
                ),
            )
            count += 1
        return count

    @cache_operation()
    async def get_cognitive_profile(self, user_id: str, *, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
        conn = self._require_conn()
        ref_now = (now or _utc_now()).isoformat()
        cur = await conn.execute(
            """
            SELECT p.user_id, p.bio_summary, p.preferred_tone, p.verbosity_level,
                   p.facts, p.negative_guidelines, p.is_learning_paused, p.auto_memory_consent
            FROM user_cognitive_profiles p
            JOIN users u ON u.id = p.user_id
            WHERE p.user_id = ? AND u.is_active = 1 AND u.expires_at > ?
            """,
            (user_id, ref_now),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        return {
            "user_id": row["user_id"],
            "bio_summary": row["bio_summary"],
            "preferred_tone": row["preferred_tone"],
            "verbosity_level": row["verbosity_level"],
            "facts": json.loads(row["facts"]),
            "negative_guidelines": json.loads(row["negative_guidelines"]),
            "is_learning_paused": bool(row["is_learning_paused"]),
            "auto_memory_consent": bool(row["auto_memory_consent"]),
        }

    @cache_operation()
    async def list_user_memories(
        self,
        user_id: str,
        *,
        limit: int = 100,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        conn = self._require_conn()
        ref_now = (now or _utc_now()).isoformat()
        cur = await conn.execute(
            """
            SELECT m.id, m.user_id, m.memory_text, m.embedding_1536, m.metadata, m.created_at
            FROM robot_memories m
            JOIN users u ON u.id = m.user_id
            WHERE m.user_id = ? AND u.is_active = 1 AND u.expires_at > ?
              AND (m.expires_at IS NULL OR m.expires_at > ?)
            ORDER BY m.created_at DESC
            LIMIT ?
            """,
            (user_id, ref_now, ref_now, limit),
        )
        rows = await cur.fetchall()
        return [
            {
                "id": r["id"],
                "user_id": r["user_id"],
                "memory_text": r["memory_text"],
                "embedding_1536": json.loads(r["embedding_1536"]) if r["embedding_1536"] else None,
                "metadata": json.loads(r["metadata"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    @cache_operation(write=True)
    async def insert_local_memory(
        self,
        user_id: str,
        memory_text: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[datetime] = None,
        memory_id: Optional[str] = None,
        expires_at: Optional[datetime] = None,
    ) -> str:
        """Guarda un recuerdo o conversación directamente en SQLite local (disponible offline)."""
        conn = self._require_conn()
        mem_id = memory_id or f"mem-{uuid.uuid4().hex[:12]}"
        ts = (created_at or _utc_now()).astimezone(timezone.utc).isoformat()
        exp = expires_at.astimezone(timezone.utc).isoformat() if expires_at else None
        await conn.execute(
            """
            INSERT OR IGNORE INTO robot_memories (id, user_id, memory_text, embedding_1536, metadata, created_at, expires_at)
            VALUES (?, ?, ?, NULL, ?, ?, ?)
            """,
            (mem_id, user_id, memory_text.strip(), json.dumps(metadata or {}, ensure_ascii=False), ts, exp),
        )
        return mem_id

    @cache_operation(write=True)
    async def record_local_memory_with_outbox(
        self,
        *,
        memory_id: str,
        user_id: str,
        memory_text: str,
        metadata: Dict[str, Any],
        created_at: datetime,
        expires_at: datetime,
    ) -> str:
        """Guarda recuerdo local y su evento Outbox en una sola transacción atómica e idempotente."""
        conn = self._require_conn()
        ts_iso = created_at.astimezone(timezone.utc).isoformat()
        exp_iso = expires_at.astimezone(timezone.utc).isoformat()
        clean = memory_text.strip()
        if not await self.get_user_role(user_id):
            raise ValueError("Usuario no autorizado para almacenar")
        profile = await self.get_cognitive_profile(user_id)
        if (profile and profile.get("is_learning_paused")) or (metadata.get("auto_save") and not (profile and profile.get("auto_memory_consent"))):
            raise ValueError("Aprendizaje pausado o consentimiento retirado")
        existing = await (await conn.execute("SELECT user_id, memory_text FROM robot_memories WHERE id = ?", (memory_id,))).fetchone()
        if existing and (existing["user_id"] != user_id or existing["memory_text"] != clean):
            raise ValueError("ID de recuerdo en conflicto")
        outbox_payload = {
            "id": memory_id,
            "user_id": user_id,
            "memory_text": clean,
            "metadata": metadata,
            "created_at": ts_iso,
            "expires_at": exp_iso,
        }
        await conn.execute(
            """
            INSERT OR IGNORE INTO robot_memories (id, user_id, memory_text, embedding_1536, metadata, created_at, expires_at)
            VALUES (?, ?, ?, NULL, ?, ?, ?)
            """,
            (memory_id, user_id, clean, json.dumps(metadata, ensure_ascii=False), ts_iso, exp_iso),
        )
        await conn.execute(
            """
            INSERT OR IGNORE INTO outbox_events (
                event_id, event_type, person_id, payload, status, retry_count, created_at
            ) VALUES (?, 'robot_memory', ?, ?, 'pending', 0, ?)
            """,
            (memory_id, user_id, json.dumps(outbox_payload, ensure_ascii=False), ts_iso),
        )
        return memory_id

    @cache_operation(write=True)
    async def purge_expired_memories(self, *, now: Optional[datetime] = None) -> int:
        conn = self._require_conn()
        ref_now = (now or _utc_now()).astimezone(timezone.utc).isoformat()
        await conn.execute("DELETE FROM outbox_events WHERE event_type = 'robot_memory' AND event_id IN (SELECT id FROM robot_memories WHERE expires_at IS NOT NULL AND expires_at <= ?)", (ref_now,))
        cur = await conn.execute("DELETE FROM robot_memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (ref_now,))
        return cur.rowcount

    @cache_operation()
    async def search_memories_by_range(
        self,
        user_id: str,
        *,
        start_utc: Optional[datetime] = None,
        end_utc: Optional[datetime] = None,
        topic: Optional[str] = None,
        limit: int = 5,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Busca recuerdos o conversaciones locales filtrados por rango de tiempo y tema."""
        conn = self._require_conn()
        ref_now = (now or _utc_now()).isoformat()
        clauses = [
            "m.user_id = ?",
            "u.is_active = 1",
            "u.expires_at > ?",
            "(m.expires_at IS NULL OR m.expires_at > ?)",
        ]
        params: List[Any] = [user_id, ref_now, ref_now]
        if start_utc is not None:
            clauses.append("m.created_at >= ?")
            params.append(start_utc.astimezone(timezone.utc).isoformat())
        if end_utc is not None:
            clauses.append("m.created_at < ?")
            params.append(end_utc.astimezone(timezone.utc).isoformat())

        fetch_limit = max(limit * 6, 40) if topic else limit
        params.append(fetch_limit)
        sql = f"""
            SELECT m.id, m.user_id, m.memory_text, m.metadata, m.created_at
            FROM robot_memories m
            JOIN users u ON u.id = m.user_id
            WHERE {' AND '.join(clauses)}
            ORDER BY m.created_at DESC
            LIMIT ?
        """
        cur = await conn.execute(sql, tuple(params))
        rows = await cur.fetchall()

        topic_terms = [t.lower() for t in (topic or "").split() if len(t) >= 3]
        results: List[Dict[str, Any]] = []
        for r in rows:
            meta = json.loads(r["metadata"]) if r["metadata"] else {}
            haystack = f"{r['memory_text']} {meta.get('topic', '')} {meta.get('summary', '')}".lower()
            if topic_terms and not any(t in haystack for t in topic_terms):
                continue
            results.append(
                {
                    "id": r["id"],
                    "user_id": r["user_id"],
                    "memory_text": r["memory_text"],
                    "metadata": meta,
                    "created_at": r["created_at"],
                }
            )
            if len(results) >= limit:
                break
        return results

    @cache_operation(write=True)
    async def save_response_feedback(
        self,
        *,
        user_id: Optional[str],
        query_text: str,
        response_text: str,
        source: str,
        reward: int,
        image_path: str = "",
    ) -> None:
        conn = self._require_conn()
        now_iso = datetime.now(timezone.utc).isoformat()
        await conn.execute(
            """
            INSERT INTO response_feedback (user_id, query_text, response_text, source, reward, image_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, query_text[:300], response_text[:500], source or "local", 1 if reward > 0 else -1, image_path[:300], now_iso),
        )

    @cache_operation()
    async def get_feedback_summary(
        self,
        *,
        user_id: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 3,
    ) -> Dict[str, Any]:
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT source,
                   SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END) AS likes,
                   SUM(CASE WHEN reward < 0 THEN 1 ELSE 0 END) AS dislikes
            FROM response_feedback
            GROUP BY source
            """
        )
        source_rows = await cur.fetchall()
        source_scores: Dict[str, Dict[str, int]] = {}
        total_likes = 0
        total_dislikes = 0
        for r in source_rows:
            lk = int(r["likes"] or 0)
            dl = int(r["dislikes"] or 0)
            source_scores[str(r["source"])] = {"likes": lk, "dislikes": dl, "net": lk - dl}
            total_likes += lk
            total_dislikes += dl

        if user_id:
            cur2 = await conn.execute(
                """
                SELECT query_text, response_text, source, reward, image_path
                FROM response_feedback
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, max(1, limit * 2)),
            )
        else:
            cur2 = await conn.execute(
                """
                SELECT query_text, response_text, source, reward, image_path
                FROM response_feedback
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit * 2),),
            )
        recent = [
            {
                "query": r["query_text"],
                "response": r["response_text"],
                "source": r["source"],
                "reward": int(r["reward"]),
                "image_path": str(r["image_path"] or ""),
            }
            for r in await cur2.fetchall()
        ]
        if query:
            terms = [t.lower() for t in query.split() if len(t) >= 4]
            if terms:
                def _rel(item: Dict[str, Any]) -> tuple[int, int]:
                    q_low = str(item.get("query", "")).lower()
                    hits = sum(1 for t in terms if t in q_low)
                    return (hits, 1 if item.get("reward", 0) < 0 else 0)
                recent.sort(key=_rel, reverse=True)
        return {
            "likes": total_likes,
            "dislikes": total_dislikes,
            "source_scores": source_scores,
            "recent": recent[:limit],
        }
