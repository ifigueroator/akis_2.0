"""Prueba de integración en solo lectura contra Odonato real (sin alterar odonato_db)."""

import os
from pathlib import Path

import pytest

from src.memory.cache_db import AkisCacheDB
from src.odonato_client.client import OdonatoBiometricClient

ODONATO_DB_DSN = os.getenv("ODONATO_DB_DSN", "")
ODONATO_API_URL = os.getenv("ODONATO_API_URL", "http://192.168.1.35:3000")


@pytest.mark.skipif(not ODONATO_DB_DSN, reason="Requiere ODONATO_DB_DSN para prueba de integración")
async def test_odonato_readonly_snapshot_and_cache_rebuild(tmp_path: Path) -> None:
    client = OdonatoBiometricClient(api_url=ODONATO_API_URL, db_dsn=ODONATO_DB_DSN)
    cache = AkisCacheDB(db_path=tmp_path / "live_cache.db")
    await client.start()
    await cache.initialize()
    try:
        assert await client.api_health() is True
        snapshot = await client.fetch_biometric_snapshot()
        assert len(snapshot["users"]) >= 1
        await cache.rebuild_from_snapshot(snapshot)
        gallery = await cache.load_active_gallery()
        assert len(gallery) >= 1
    finally:
        await cache.close()
        await client.stop()

