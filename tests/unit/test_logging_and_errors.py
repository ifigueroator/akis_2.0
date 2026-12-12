import json
import logging

from src.core.errors import AkisError, ConfigurationError, DependencyUnavailableError
from src.core.logging import StructuredJsonFormatter, correlation_context, redact_secrets


def test_error_hierarchy_flags() -> None:
    cfg_err = ConfigurationError("bad env")
    dep_err = DependencyUnavailableError("odonato down", dependency="odonato")
    assert isinstance(cfg_err, AkisError)
    assert cfg_err.recoverable is False
    assert dep_err.recoverable is True
    assert dep_err.dependency == "odonato"


def test_secret_redaction_and_structured_json_formatter() -> None:
    raw = "Error conectando postgres://odonato:mi_clave_2026@192.168.1.35:5432/odonato_db token=abc999"
    clean = redact_secrets(raw)
    assert "mi_clave_2026" not in clean
    assert "abc999" not in clean

    formatter = StructuredJsonFormatter()
    with correlation_context("req-42"):
        record = logging.LogRecord(
            name="akis.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg=raw,
            args=(),
            exc_info=None,
        )
        parsed = json.loads(formatter.format(record))

    assert parsed["correlation_id"] == "req-42"
    assert "mi_clave_2026" not in parsed["message"]
    assert "abc999" not in parsed["message"]

