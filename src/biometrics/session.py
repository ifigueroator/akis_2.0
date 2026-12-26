"""Gestión de sesión de identidad, separación KNOWN/AUTHENTICATED y permisos."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import uuid4

from src.core.errors import SecurityBoundaryError
from src.interfaces.biometrics import BiometricDecision, IdentityState
from src.memory.cache_db import AkisCacheDB


@dataclass(frozen=True)
class ActiveSession:
    person_id: Optional[str]
    display_name: str
    role: str
    state: IdentityState
    expires_at: datetime
    session_id: str = field(default_factory=lambda: uuid4().hex[:12])


class IdentitySessionManager:
    """Controla la sesión activa y exige autenticación + permisos para acciones sensibles."""

    def __init__(self, cache: AkisCacheDB, session_ttl_s: int = 120) -> None:
        self.cache = cache
        self.session_ttl_s = session_ttl_s
        self._current: Optional[ActiveSession] = None

    def current_session(self, *, now: Optional[datetime] = None) -> Optional[ActiveSession]:
        if self._current is None:
            return None
        ref = now or datetime.now(timezone.utc)
        if ref >= self._current.expires_at:
            self._current = None
            return None
        return self._current

    def refresh_current(self, *, now: Optional[datetime] = None) -> Optional[ActiveSession]:
        """Renueva el TTL de la sesión vigente durante una conversación activa."""
        sess = self.current_session(now=now)
        if sess is None:
            return None
        if sess.state == IdentityState.AUTHENTICATED:
            return sess  # La conversación no extiende la autenticación.
        ref = now or datetime.now(timezone.utc)
        self._current = ActiveSession(
            person_id=sess.person_id,
            display_name=sess.display_name,
            role=sess.role,
            state=sess.state,
            expires_at=ref + timedelta(seconds=self.session_ttl_s),
            session_id=sess.session_id,
        )
        return self._current

    def clear(self) -> None:
        self._current = None

    async def apply_decision(
        self,
        decision: BiometricDecision,
        *,
        now: Optional[datetime] = None,
    ) -> Optional[ActiveSession]:
        ref = now or datetime.now(timezone.utc)
        if decision.state not in (IdentityState.KNOWN, IdentityState.AUTHENTICATED) or not decision.person_id or not decision.liveness_verified:
            self.clear()
            return None

        role = await self.cache.get_user_role(decision.person_id, now=ref)
        if role is None:
            # Usuario revocado, inactivo o con caché offline caducada
            self._current = None
            return None

        keep_sid = (
            self._current.session_id
            if (
                self._current is not None
                and self._current.person_id == decision.person_id
                and self._current.state == decision.state
                and ref < self._current.expires_at
            )
            else uuid4().hex[:12]
        )
        self._current = ActiveSession(
            person_id=decision.person_id,
            display_name=decision.display_name or "Usuario",
            role=role,
            state=decision.state,
            expires_at=ref + timedelta(seconds=self.session_ttl_s),
            session_id=keep_sid,
        )
        return self._current

    async def require_permission(
        self,
        *,
        require_authenticated: bool = False,
        allowed_roles: tuple[str, ...] = ("admin", "caregiver", "user"),
        now: Optional[datetime] = None,
    ) -> ActiveSession:
        """Verifica sesión vigente, estado y rol antes de acciones sensibles."""
        sess = self.current_session(now=now)
        if sess is None or not sess.person_id:
            raise SecurityBoundaryError("No hay sesión de identidad activa")
        if require_authenticated and sess.state != IdentityState.AUTHENTICATED:
            raise SecurityBoundaryError("Acción sensible requiere estado AUTHENTICATED (1:1)")
        # Revalidar en caché por si el usuario fue revocado o caducó offline
        role = await self.cache.get_user_role(sess.person_id, now=now)
        if role is None or role not in allowed_roles or self.current_session(now=now) != sess:
            self._current = None
            raise SecurityBoundaryError("Permisos insuficientes o identidad revocada/caducada")
        return sess

