from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

from knowledge_assistant.ingestion.models import DocumentChunk
from knowledge_assistant.retrieval.models import RetrievalResult

MetadataFilter = Callable[[DocumentChunk], bool]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[RetrievalResult]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievalResult]:
    """Fuse ranked lists using reciprocal rank fusion (RRF)."""
    if k < 0:
        raise ValueError("k cannot be negative")

    scores: dict[str, float] = {}
    chunks: dict[str, DocumentChunk] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            chunk_id = result.chunk.chunk_id
            chunks.setdefault(chunk_id, result.chunk)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        fused = fused[: max(top_k, 0)]

    return [
        RetrievalResult(chunk=chunks[chunk_id], score=score, rank=rank)
        for rank, (chunk_id, score) in enumerate(fused, start=1)
    ]


def apply_metadata_filters(
    chunks: Iterable[DocumentChunk],
    filters: Mapping[str, object] | None,
) -> list[DocumentChunk]:
    """Filter by chunk fields or document metadata fields before retrieval."""
    if not filters:
        return list(chunks)

    filtered: list[DocumentChunk] = []
    for chunk in chunks:
        if all(_matches_filter(chunk, key, value) for key, value in filters.items()):
            filtered.append(chunk)
    return filtered


def filter_retrieval_results(
    results: Iterable[RetrievalResult],
    filters: Mapping[str, object] | None,
) -> list[RetrievalResult]:
    chunks = apply_metadata_filters((result.chunk for result in results), filters)
    allowed_ids = {chunk.chunk_id for chunk in chunks}
    kept = [result for result in results if result.chunk.chunk_id in allowed_ids]
    return [
        RetrievalResult(chunk=result.chunk, score=result.score, rank=rank)
        for rank, result in enumerate(kept, start=1)
    ]


def _matches_filter(chunk: DocumentChunk, key: str, expected: object) -> bool:
    if hasattr(chunk, key):
        actual = getattr(chunk, key)
    else:
        actual = getattr(chunk.metadata, key, None)

    if isinstance(expected, (list, tuple, set, frozenset)):
        return actual in expected
    if callable(expected):
        return bool(expected(actual))
    return actual == expected
