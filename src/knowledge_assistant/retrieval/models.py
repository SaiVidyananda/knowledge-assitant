from collections.abc import Mapping
from dataclasses import dataclass

from knowledge_assistant.ingestion.models import DocumentChunk


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunk: DocumentChunk
    score: float
    rank: int = 0


@dataclass(frozen=True, slots=True)
class TransformedQuery:
    original_query: str
    queries: tuple[str, ...]
    metadata_filters: Mapping[str, object] | None = None
