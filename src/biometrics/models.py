"""Modelos versionados y estructuras biométricas para AKIS 2.0."""

from dataclasses import dataclass
from typing import Tuple

FACE_API_SPEC_ID = "vladmandic-face-api"
FACE_API_SPEC_VERSION = "1.7.15"
FACE_API_PREPROC_VERSION = "rgb-crop-v1"


@dataclass(frozen=True)
class EmbeddingSpec:
    model_id: str = FACE_API_SPEC_ID
    model_version: str = FACE_API_SPEC_VERSION
    preprocessing_version: str = FACE_API_PREPROC_VERSION
    dimension: int = 128

    def is_compatible_with(self, other: "EmbeddingSpec") -> bool:
        return (
            self.model_id == other.model_id
            and self.model_version == other.model_version
            and self.preprocessing_version == other.preprocessing_version
            and self.dimension == other.dimension
        )


@dataclass(frozen=True)
class StoredIdentity:
    person_id: str
    display_name: str
    embedding: Tuple[float, ...]
    spec: EmbeddingSpec = EmbeddingSpec()
    is_active: bool = True
    enrollment_version: int = 1

