from pathlib import Path

from config.settings import AkisSettings


def test_settings_defaults_and_secret_redaction(monkeypatch) -> None:
    monkeypatch.setenv("ODONATO_DB_DSN", "postgres://user:super_secret@192.168.1.35:5432/odonato_db")
    monkeypatch.setenv("AKIS_API_TOKEN", "tok_12345")

    cfg = AkisSettings(_env_file=None)
    assert cfg.akis_robotics_enabled is False
    assert cfg.akis_event_queue_maxsize == 256
    assert cfg.akis_cache_db_path == Path("data/akis_cache.db")
    assert "super_secret" not in repr(cfg)
    assert "tok_12345" not in repr(cfg)
    assert cfg.akis_api_token.get_secret_value() == "tok_12345"

