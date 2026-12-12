"""Seguimiento de rutinas, línea base de actividad y detección de inactividad."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Optional


@dataclass
class UserActivityState:
    user_id: str
    last_activity_at: datetime
    observation_count: int = 0
    hourly_histogram: Dict[int, int] = field(default_factory=dict)


class RoutineManager:
    """Evalúa inactividad inusual evitando falsos positivos en horario de descanso."""

    def __init__(
        self,
        inactivity_threshold_minutes: int = 180,
        active_start_hour: int = 7,
        active_end_hour: int = 22,
        min_baseline_observations: int = 3,
    ) -> None:
        self.inactivity_threshold_minutes = inactivity_threshold_minutes
        self.active_start_hour = active_start_hour
        self.active_end_hour = active_end_hour
        self.min_baseline_observations = min_baseline_observations
        self._states: Dict[str, UserActivityState] = {}

    def record_activity(self, user_id: str, *, at: Optional[datetime] = None) -> None:
        ts = at or datetime.now(timezone.utc)
        st = self._states.get(user_id)
        if st is None:
            st = UserActivityState(user_id=user_id, last_activity_at=ts)
            self._states[user_id] = st
        st.last_activity_at = ts
        st.observation_count += 1
        st.hourly_histogram[ts.hour] = st.hourly_histogram.get(ts.hour, 0) + 1

    def is_within_active_hours(self, local_dt: datetime) -> bool:
        return self.active_start_hour <= local_dt.hour < self.active_end_hour

    def check_unusual_inactivity(self, user_id: str, *, now: Optional[datetime] = None) -> bool:
        """Retorna True solo si hay línea base suficiente, horario activo y umbral superado."""
        st = self._states.get(user_id)
        if st is None or st.observation_count < self.min_baseline_observations:
            return False

        ref = now or datetime.now(timezone.utc)
        if not self.is_within_active_hours(ref):
            return False

        elapsed_min = (ref - st.last_activity_at).total_seconds() / 60.0
        return elapsed_min >= self.inactivity_threshold_minutes

    def build_wellbeing_prompt(self, display_name: str) -> str:
        """Pregunta amable de bienestar, sin emitir diagnóstico médico."""
        return f"Hola {display_name}, hace un rato que no te escucho. ¿Te encuentras bien?"

