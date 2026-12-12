"""Contratos de detección, reconocimiento facial, liveness y estados biométricos (Fases 3-4)."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Protocol, Tuple


class IdentityState(str, Enum):
    KNOWN = "KNOWN"
    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    AUTHENTICATED = "AUTHENTICATED"
    REJECTED = "REJECTED"
    LOW_QUALITY = "LOW_QUALITY"
    SPOOF_SUSPECTED = "SPOOF_SUSPECTED"


@dataclass(frozen=True)
class FaceDetection:
    bbox: Tuple[int, int, int, int]
    confidence: float
    landmarks: Tuple[Tuple[float, float], ...] = ()


@dataclass(frozen=True)
class EmbeddingRecord:
    vector: Tuple[float, ...]
    model_id: str
    model_version: str
    preprocessing_version: str
    dimension: int = 128


@dataclass(frozen=True)
class BiometricDecision:
    state: IdentityState
    person_id: Optional[str] = None
    display_name: Optional[str] = None
    score: float = 0.0
    liveness_verified: bool = False
    reasons: List[str] = field(default_factory=list)


class IFaceDetector(Protocol):
    def detect(self, frame_bytes: bytes, width: int, height: int) -> List[FaceDetection]: ...


class IFaceRecognizer(Protocol):
    def extract_embedding(self, aligned_face_bytes: bytes) -> Optional[EmbeddingRecord]: ...
    async def identify(self, record: EmbeddingRecord) -> BiometricDecision: ...
    async def verify(self, person_id: str, record: EmbeddingRecord) -> BiometricDecision: ...


class ILivenessEvaluator(Protocol):
    async def evaluate(self, frame_bytes: bytes, detection: FaceDetection) -> bool: ...

