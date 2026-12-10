from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from knowledge_assistant.retrieval.models import RetrievalResult


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Reorder retrieval candidates for a query."""


class IdentityReranker:
    """No-op reranker for a lightweight baseline."""

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        del query
        kept = list(results) if top_k is None else list(results[:top_k])
        return [
            RetrievalResult(chunk=result.chunk, score=result.score, rank=rank)
            for rank, result in enumerate(kept, start=1)
        ]


class CrossEncoderReranker:
    """Configurable sentence-transformer cross-encoder reranker."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "Cross-encoder reranking requires the 'sentence-transformers' package."
            ) from exc

        self._model = CrossEncoder(model_name)
        self._model_name = model_name
        self._batch_size = batch_size

    @property
    def model_name(self) -> str:
        return self._model_name

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        if not results:
            return []

        pairs = [(query, result.chunk.text) for result in results]
        try:
            scores = self._model.predict(pairs, batch_size=self._batch_size)
        except Exception as exc:
            raise RuntimeError(f"Cross-encoder reranking failed: {exc}") from exc

        scored = sorted(
            zip(results, map(float, scores), strict=True),
            key=lambda item: (-item[1], item[0].rank),
        )
        if top_k is not None:
            scored = scored[: max(top_k, 0)]

        return [
            RetrievalResult(chunk=result.chunk, score=float(score), rank=rank)
            for rank, (result, score) in enumerate(scored, start=1)
        ]
