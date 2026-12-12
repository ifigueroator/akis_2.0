"""Prueba cognitiva en solo lectura contra Ollama embeddings (1536D) y odonato_db."""

import os

import pytest

from src.cognitive.odonato_memory import OdonatoCognitiveClient

ODONATO_DB_DSN = os.getenv("ODONATO_DB_DSN", "")
ODONATO_OLLAMA_URL = os.getenv("ODONATO_OLLAMA_URL", "http://192.168.1.35:11434")


@pytest.mark.skipif(not ODONATO_DB_DSN, reason="Requiere ODONATO_DB_DSN para prueba cognitiva real")
async def test_odonato_1536d_embedding_and_cognitive_lookup() -> None:
    client = OdonatoCognitiveClient(
        ollama_url=ODONATO_OLLAMA_URL,
        embedding_model="qwen3-embedding:4b",
        embedding_dim=1536,
        db_dsn=ODONATO_DB_DSN,
    )
    await client.start()
    try:
        vec = await client.embed_text("Recordatorio de medicamento por la mañana")
        assert len(vec) == 1536

        # Consultar un usuario real activo (solo lectura)
        assert client._pool is not None
        async with client._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT id::text AS id FROM users WHERE is_active = TRUE LIMIT 1")
        assert row is not None
        pid = row["id"]

        profile = await client.fetch_profile(pid)
        assert profile is not None
        memories = await client.search_memories(pid, vec, top_k=3, min_similarity=0.0)
        assert all(m["user_id"] == pid for m in memories)
    finally:
        await client.stop()

