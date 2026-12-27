"""Módulo de acompañamiento proactivo opcional con control de usuario y cortesía."""

from datetime import datetime
import time
from typing import Callable, List, Optional


class ProactiveCompanion:
    """Decide cuándo y qué preguntar por iniciativa propia sin resultar invasivo."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        idle_before_initiate_s: float = 45.0,
        cooldown_s: float = 120.0,
        max_daily_initiatives: int = 8,
        active_start_hour: int = 0,
        active_end_hour: int = 24,
        now_fn: Optional[Callable[[], datetime]] = None,
        mono_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.enabled = enabled
        self.idle_before_initiate_s = idle_before_initiate_s
        self.cooldown_s = cooldown_s
        self.max_daily_initiatives = max_daily_initiatives
        self.active_start_hour = active_start_hour
        self.active_end_hour = active_end_hour
        self._now_fn = now_fn or (lambda: datetime.now().astimezone())
        self._mono_fn = mono_fn or time.monotonic

        now_m = self._mono_fn()
        self.last_user_activity_ts: float = now_m
        self.last_proactive_ts: float = 0.0
        self.backoff_multiplier: float = 1.0
        self.daily_date: str = self._now_fn().date().isoformat()
        self.daily_count: int = 0
        self._prompt_index: int = 0
        self.awaiting_proactive_reply: bool = False

    def set_enabled(self, value: bool) -> None:
        self.enabled = bool(value)
        if not self.enabled:
            self.awaiting_proactive_reply = False

    def record_user_activity(self) -> None:
        self.last_user_activity_ts = self._mono_fn()
        if self.awaiting_proactive_reply:
            self.awaiting_proactive_reply = False
            self.backoff_multiplier = 1.0

    def record_ignored_or_declined(self) -> None:
        self.awaiting_proactive_reply = False
        self.backoff_multiplier = min(4.0, self.backoff_multiplier * 2.0)

    def _sync_day(self, now_dt: datetime) -> None:
        today = now_dt.date().isoformat()
        if today != self.daily_date:
            self.daily_date = today
            self.daily_count = 0
            self.backoff_multiplier = 1.0

    def can_initiate(
        self,
        *,
        has_recognized_user: bool,
        is_busy: bool = False,
        is_muted: bool = False,
    ) -> bool:
        if not self.enabled or not has_recognized_user or is_busy or is_muted:
            return False
        now_dt = self._now_fn()
        self._sync_day(now_dt)
        if not (self.active_start_hour <= now_dt.hour < self.active_end_hour):
            return False
        if self.daily_count >= self.max_daily_initiatives:
            return False
        now_m = self._mono_fn()
        if (now_m - self.last_user_activity_ts) < self.idle_before_initiate_s:
            return False
        effective_cooldown = self.cooldown_s * self.backoff_multiplier
        if self.last_proactive_ts > 0.0 and (now_m - self.last_proactive_ts) < effective_cooldown:
            return False
        return True

    def next_local_opener(self, user_name: str, recent_topics: Optional[List[str]] = None) -> str:
        name = user_name or "amigo"
        hour = self._now_fn().hour
        greeting = "Buenos días" if hour < 12 else ("Buenas tardes" if hour < 20 else "Buenas noches")
        candidates = [
            f"{greeting}, {name}. ¿Cómo te sientes hoy?",
            f"Te noto callado hace un rato, {name}. ¿Te gustaría conversar de algún tema o te cuento algo interesante?",
            f"{name}, si quieres podemos charlar un momento o repasar si tienes algo pendiente hoy.",
        ]
        if recent_topics:
            topic = recent_topics[0].strip()
            if topic:
                candidates.insert(
                    1,
                    f"{name}, hace poco hablamos sobre {topic}. ¿Te gustaría profundizar en ese tema o prefieres hablar de otra cosa?",
                )
        msg = candidates[self._prompt_index % len(candidates)]
        self._prompt_index += 1
        return msg

    def mark_initiated(self) -> None:
        now_dt = self._now_fn()
        self._sync_day(now_dt)
        self.last_proactive_ts = self._mono_fn()
        self.daily_count += 1
        self.awaiting_proactive_reply = True
