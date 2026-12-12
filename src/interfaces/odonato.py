"""Contratos de integración con Odonato y caché local reconstruible (Fases 4 y 7)."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol


@dataclass(frozen=True)
class AuthorizedPerson:
    person_id: str
    display_name: str
    role: str
    is_active: bool
    updated_at: Optional[datetime] = None


@dataclass(frozen=True)
class CognitiveContext:
    person_id: str
    preferred_tone: str = "warm"
    verbosity_level: int = 2
    bio_summary: str = ""
    facts: List[str] = field(default_factory=list)
    negative_guidelines: List[str] = field(default_factory=list)
    memories: List[str] = field(default_factory=list)


class IOdonatoClient(Protocol):
    async def health_check(self) -> bool: ...
    async def fetch_authorized_users(self) -> List[AuthorizedPerson]: ...
    async def fetch_cognitive_context(self, person_id: str, query: str) -> Optional[CognitiveContext]: ...


class ICacheStore(Protocol):
    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    async def rebuild_from_snapshot(self, payload: Dict[str, Any]) -> None: ...


class ISyncRepository(Protocol):
    async def enqueue_event(self, event_type: str, payload: Dict[str, Any]) -> str: ...
    async def flush_pending(self) -> int: ...

