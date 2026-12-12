"""Jerarquía tipada de errores de AKIS 2.0."""

from typing import Optional


class AkisError(Exception):
    """Error base de dominio e infraestructura en AKIS 2.0."""

    def __init__(self, message: str, *, code: str = "AKIS_ERROR", recoverable: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.recoverable = recoverable


class ConfigurationError(AkisError):
    """Error de configuración o variables de entorno inválidas."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="CONFIGURATION_ERROR", recoverable=False)


class OperationTimeoutError(AkisError):
    """Expiración de tiempo máximo en una operación o servicio."""

    def __init__(self, message: str, *, timeout_s: Optional[float] = None) -> None:
        super().__init__(message, code="OPERATION_TIMEOUT", recoverable=True)
        self.timeout_s = timeout_s


class CancelledOperationError(AkisError):
    """Operación cancelada de forma explícita (p. ej. interrupción de voz o shutdown)."""

    def __init__(self, message: str = "Operación cancelada") -> None:
        super().__init__(message, code="OPERATION_CANCELLED", recoverable=True)


class DependencyUnavailableError(AkisError):
    """Dependencia externa o local temporalmente no disponible (ej. Odonato offline)."""

    def __init__(self, message: str, *, dependency: str) -> None:
        super().__init__(message, code="DEPENDENCY_UNAVAILABLE", recoverable=True)
        self.dependency = dependency


class QueueFullError(AkisError):
    """Cola acotada saturada cuando la política es rechazar nuevos elementos."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="QUEUE_FULL", recoverable=True)


class ContractViolationError(AkisError):
    """Datos o invocación que incumplen un contrato de interfaz."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="CONTRACT_VIOLATION", recoverable=False)


class SecurityBoundaryError(AkisError):
    """Intento de operación no autorizada o fuera de límites de seguridad."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="SECURITY_BOUNDARY", recoverable=False)

