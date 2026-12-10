from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from knowledge_assistant.ingestion.models import DocumentChunk
from knowledge_assistant.retrieval.models import RetrievalResult

_TOKEN_PATTERN = re.compile(r"\b[^\W_][^\s]*\b", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(text)]


class BM25Retriever:
    """Lightweight in-memory BM25 retriever for exact terms and identifiers."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 cannot be negative")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")

        self._chunks = list(chunks)
        self._k1 = k1
        self._b = b
        self._term_frequencies: list[Counter[str]] = []
        document_lengths: list[int] = []

        for chunk in self._chunks:
            frequencies = Counter(_tokenize(chunk.text))
            self._term_frequencies.append(frequencies)
            document_lengths.append(sum(frequencies.values()))

        self._document_count = len(self._chunks)
        self._average_document_length = (
            sum(document_lengths) / self._document_count if self._document_count else 0.0
        )

        document_frequency: Counter[str] = Counter()
        for frequencies in self._term_frequencies:
            document_frequency.update(frequencies.keys())
        self._document_frequency = document_frequency

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        if top_k <= 0 or not self._chunks:
            return []

        query_terms = _tokenize(query)
        scored: list[tuple[float, int]] = []
        for index, frequencies in enumerate(self._term_frequencies):
            document_length = sum(frequencies.values())
            score = 0.0
            for term in set(query_terms):
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue

                df = self._document_frequency[term]
                idf = math.log(1.0 + (self._document_count - df + 0.5) / (df + 0.5))
                denominator = frequency + self._k1 * (
                    1
                    - self._b
                    + self._b * document_length / max(self._average_document_length, 1.0)
                )
                score += idf * (frequency * (self._k1 + 1)) / denominator

            if score > 0:
                scored.append((score, index))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            RetrievalResult(chunk=self._chunks[index], score=float(score), rank=rank)
            for rank, (score, index) in enumerate(scored[:top_k], start=1)
        ]
