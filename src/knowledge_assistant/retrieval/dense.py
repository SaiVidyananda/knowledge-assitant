from __future__ import annotations

import math
from collections.abc import Sequence

from knowledge_assistant.embeddings.provider import EmbeddingProvider
from knowledge_assistant.ingestion.models import DocumentChunk
from knowledge_assistant.retrieval.models import RetrievalResult


class DenseRetriever:
    """In-memory cosine-similarity retriever for embedded document chunks."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
        provider: EmbeddingProvider,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must contain the same number of items")

        self._chunks = list(chunks)
        vectors = [list(vector) for vector in embeddings]
        if vectors:
            width = len(vectors[0])
            if any(len(vector) != width for vector in vectors):
                raise ValueError("all embeddings must have the same dimension")
            if width != provider.dimension:
                raise ValueError(
                    f"embedding width {width} does not match provider dimension "
                    f"{provider.dimension}"
                )

        self._embeddings = vectors
        self._provider = provider

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        if top_k <= 0:
            return []

        query_vector = self._provider.embed_query(query)
        if not query_vector:
            return []

        scored = [
            (_cosine_similarity(query_vector, vector), index)
            for index, vector in enumerate(self._embeddings)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))

        results: list[RetrievalResult] = []
        for rank, (score, index) in enumerate(scored[:top_k], start=1):
            results.append(
                RetrievalResult(chunk=self._chunks[index], score=float(score), rank=rank)
            )
        return results


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("cosine similarity vectors must have the same dimension")

    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
