"""Motor de decisión biométrica 1:N y 1:1 con versionado estricto y separación de estados."""

from typing import List, Sequence, Tuple
import numpy as np

from src.core.errors import ContractViolationError
from src.interfaces.biometrics import BiometricDecision, EmbeddingRecord, IdentityState

from .models import EmbeddingSpec, StoredIdentity


def l2_normalize(vector: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if arr.ndim != 1 or not np.isfinite(arr).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ContractViolationError("Vector biométrico nulo (norma ~ 0)")
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


class BiometricMatcher:
    """Compara embeddings versionados evitando mezclar modelos incompatibles."""

    def __init__(
        self,
        expected_spec: EmbeddingSpec = EmbeddingSpec(),
        cosine_threshold: float = 0.85,
        l2_threshold: float = 0.55,
        min_ambiguity_margin: float = 0.03,
    ) -> None:
        self.expected_spec = expected_spec
        self.cosine_threshold = cosine_threshold
        self.l2_threshold = l2_threshold
        self.min_ambiguity_margin = min_ambiguity_margin

    def _validate_query(self, record: EmbeddingRecord) -> np.ndarray:
        record_spec = EmbeddingSpec(
            model_id=record.model_id,
            model_version=record.model_version,
            preprocessing_version=record.preprocessing_version,
            dimension=record.dimension,
        )
        if not self.expected_spec.is_compatible_with(record_spec):
            raise ContractViolationError(
                f"Embedding incompatible: esperado {self.expected_spec}, recibido {record_spec}"
            )
        if len(record.vector) != self.expected_spec.dimension:
            raise ContractViolationError(f"Dimensión inválida: {len(record.vector)}")
        return l2_normalize(record.vector)

    def identify(
        self,
        query: EmbeddingRecord,
        gallery: Sequence[StoredIdentity],
        *,
        quality_ok: bool = True,
        liveness_verified: bool = False,
    ) -> BiometricDecision:
        """Identificación 1:N. Reconocer (KNOWN) nunca equivale a AUTHENTICATED."""
        if not quality_ok:
            return BiometricDecision(state=IdentityState.LOW_QUALITY, reasons=["quality_failed"])
        if not liveness_verified:
            return BiometricDecision(state=IdentityState.SPOOF_SUSPECTED, reasons=["liveness_not_verified"])

        q_vec = self._validate_query(query)
        candidates: List[Tuple[float, float, StoredIdentity]] = []
        for ident in gallery:
            if not ident.is_active or not self.expected_spec.is_compatible_with(ident.spec):
                continue
            try:
                if len(ident.embedding) != self.expected_spec.dimension:
                    continue
                s_vec = l2_normalize(ident.embedding)
            except (ContractViolationError, ValueError, TypeError):
                continue
            cos = cosine_similarity(q_vec, s_vec)
            dist = l2_distance(q_vec, s_vec)
            candidates.append((cos, dist, ident))

        if not candidates:
            return BiometricDecision(state=IdentityState.UNKNOWN, reasons=["empty_gallery"])

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_cos, best_dist, best_ident = candidates[0]

        if best_cos < self.cosine_threshold or best_dist > self.l2_threshold:
            return BiometricDecision(
                state=IdentityState.UNKNOWN,
                score=round(best_cos, 4),
                liveness_verified=True,
                reasons=["below_threshold"],
            )

        competitor = next((c for c in candidates[1:] if c[2].person_id != best_ident.person_id), None)
        if competitor is not None:
            if best_cos - competitor[0] < self.min_ambiguity_margin:
                return BiometricDecision(
                    state=IdentityState.UNKNOWN,
                    score=round(best_cos, 4),
                    liveness_verified=True,
                    reasons=["ambiguous_match"],
                )

        return BiometricDecision(
            state=IdentityState.KNOWN,
            person_id=best_ident.person_id,
            display_name=best_ident.display_name,
            score=round(best_cos, 4),
            liveness_verified=True,
            reasons=["1_to_N_match"],
        )

    def verify(
        self,
        person_id: str,
        query: EmbeddingRecord,
        gallery: Sequence[StoredIdentity],
        *,
        quality_ok: bool = True,
        liveness_verified: bool = False,
    ) -> BiometricDecision:
        """Verificación 1:1 contra una identidad declarada."""
        if not quality_ok:
            return BiometricDecision(state=IdentityState.LOW_QUALITY, reasons=["quality_failed"])
        if not liveness_verified:
            return BiometricDecision(state=IdentityState.SPOOF_SUSPECTED, reasons=["liveness_not_verified"])

        q_vec = self._validate_query(query)
        target_records = [
            g for g in gallery
            if g.person_id == person_id and g.is_active and self.expected_spec.is_compatible_with(g.spec)
        ]
        if not target_records:
            return BiometricDecision(state=IdentityState.REJECTED, reasons=["identity_not_found_or_inactive"])

        best_cos = -1.0
        best_dist = float("inf")
        best_name = target_records[0].display_name
        for rec in target_records:
            try:
                if len(rec.embedding) != self.expected_spec.dimension:
                    continue
                s_vec = l2_normalize(rec.embedding)
            except (ContractViolationError, ValueError, TypeError):
                continue
            cos = cosine_similarity(q_vec, s_vec)
            dist = l2_distance(q_vec, s_vec)
            if cos > best_cos:
                best_cos = cos
                best_dist = dist

        if best_cos >= self.cosine_threshold and best_dist <= self.l2_threshold:
            return BiometricDecision(
                state=IdentityState.AUTHENTICATED,
                person_id=person_id,
                display_name=best_name,
                score=round(best_cos, 4),
                liveness_verified=True,
                reasons=["1_to_1_verified"],
            )
        return BiometricDecision(
            state=IdentityState.REJECTED,
            person_id=person_id,
            score=round(best_cos, 4),
            liveness_verified=True,
            reasons=["verification_failed"],
        )

