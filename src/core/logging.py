"""Logging estructurado con correlación por request_id y redacción de secretos."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import re
from typing import Iterator, Optional

_correlation_id_var: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)

_SECRET_PATTERN = re.compile(
    r"(postgres(?:ql)?://[^:\s]+:)([^@\s]+)(@)|"
    r"((?:token|secret|password|dsn|api_key)\s*[=:]\s*)([^\s,;\"']+)",
    re.IGNORECASE,
)


def set_correlation_id(correlation_id: Optional[str]) -> None:
    """Fija el correlation_id actual en el contexto asíncrono."""
    _correlation_id_var.set(correlation_id)


def get_correlation_id() -> Optional[str]:
    """Obtiene el correlation_id activo en el contexto."""
    return _correlation_id_var.get()


@contextmanager
def correlation_context(correlation_id: str) -> Iterator[str]:
    """Context manager que asigna y restaura correlation_id."""
    token = _correlation_id_var.set(correlation_id)
    try:
        yield correlation_id
    finally:
        _correlation_id_var.reset(token)


def redact_secrets(text: str) -> str:
    """Oculta credenciales o tokens si aparecieran en mensajes de log."""
    def _replace(match: re.Match[str]) -> str:
        if match.group(1):
            return f"{match.group(1)}***{match.group(3)}"
        return f"{match.group(4)}***"

    return _SECRET_PATTERN.sub(_replace, text)


class StructuredJsonFormatter(logging.Formatter):
    """Formateador JSON estructurado con timestamp UTC y correlation_id."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
            "correlation_id": getattr(record, "correlation_id", None) or get_correlation_id(),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


class PlainRedactedFormatter(logging.Formatter):
    """Formateador legible para consola con redacción y correlation_id."""

    def format(self, record: logging.LogRecord) -> str:
        corr = getattr(record, "correlation_id", None) or get_correlation_id() or "-"
        msg = redact_secrets(record.getMessage())
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        base = f"{ts} [{record.levelname}] [{corr}] {record.name}: {msg}"
        if record.exc_info:
            base += "\n" + redact_secrets(self.formatException(record.exc_info))
        return base


def configure_logging(level: str = "INFO", json_format: bool = True) -> logging.Logger:
    """Configura el logger raíz de AKIS de forma idempotente."""
    root = logging.getLogger("akis")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False

    handler = logging.StreamHandler()
    handler.setFormatter(StructuredJsonFormatter() if json_format else PlainRedactedFormatter())

    root.handlers.clear()
    root.addHandler(handler)
    return root


def get_logger(name: str) -> logging.Logger:
    """Devuelve un logger hijo bajo el namespace 'akis'."""
    if name.startswith("akis."):
        return logging.getLogger(name)
    return logging.getLogger(f"akis.{name}")

