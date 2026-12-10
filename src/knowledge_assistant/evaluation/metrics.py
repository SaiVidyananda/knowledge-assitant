from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from knowledge_assistant.evaluation.datasets import EvaluationExample
from knowledge_assistant.retrieval.models import RetrievalResult

if TYPE_CHECKING:
    from knowledge_assistant.generation.pipeline import GenerationResponse

_TOKEN_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)
_INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find sufficient supporting information in the available documents "
    "to answer this question confidently."
)


def retrieval_metrics(
    example: EvaluationExample,
    results: Sequence[RetrievalResult],
    *,
    k: int,
) -> dict[str, float]:
    """Compute chunk/document relevance Recall@K, Precision@K, MRR, and nDCG@K."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not example.relevant_chunk_ids and not example.relevant_document_ids:
        return {}

    relevant_chunks = set(example.relevant_chunk_ids)
    relevant_documents = set(example.relevant_document_ids)
    retrieved = list(results[:k])

    if relevant_chunks:
        relevance = [result.chunk.chunk_id in relevant_chunks for result in retrieved]
        relevant_count = len(relevant_chunks)
    else:
        seen_documents: set[str] = set()
        relevance = []
        for result in retrieved:
            document_id = result.chunk.metadata.document_id
            is_new_relevant_document = (
                document_id in relevant_documents and document_id not in seen_documents
            )
            relevance.append(is_new_relevant_document)
            seen_documents.add(document_id)
        relevant_count = len(relevant_documents)
    hits = sum(relevance)

    reciprocal_rank = next(
        (1.0 / rank for rank, relevant in enumerate(relevance, start=1) if relevant),
        0.0,
    )
    dcg = sum(
        1.0 / math.log2(rank + 1) for rank, relevant in enumerate(relevance, start=1) if relevant
    )
    ideal_count = min(relevant_count, k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))

    return {
        f"retrieval/recall_at_{k}": hits / relevant_count if relevant_count else 0.0,
        f"retrieval/precision_at_{k}": hits / k,
        "retrieval/mrr": reciprocal_rank,
        f"retrieval/ndcg_at_{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def generation_metrics(
    example: EvaluationExample,
    response: GenerationResponse,
    human_ratings: Mapping[str, float] | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "abstention/correct": float(_is_abstention(response.answer) == (not example.answerable)),
        "citation/invalid_count": float(len(response.invalid_citation_ids)),
    }

    if example.expected_answer is not None:
        metrics["generation/answer_token_f1"] = answer_token_f1(
            response.answer,
            example.expected_answer,
        )

    if example.answerable:
        expected_chunks = set(example.relevant_chunk_ids)
        expected_documents = set(example.relevant_document_ids)
        if expected_chunks or expected_documents:
            cited = [
                citation
                for citation in response.citations
                if (
                    citation.chunk_id in expected_chunks
                    if expected_chunks
                    else citation.document_id in expected_documents
                )
            ]
            total_cited = len(response.citations)
            relevant_count = len(expected_chunks) if expected_chunks else len(expected_documents)
            metrics["citation/precision"] = len(cited) / total_cited if total_cited else 0.0
            relevant_citation_ids = (
                {citation.chunk_id for citation in cited}
                if expected_chunks
                else {citation.document_id for citation in cited}
            )
            metrics["citation/coverage"] = (
                len(relevant_citation_ids) / relevant_count if relevant_count else 0.0
            )

    for metric, score in (human_ratings or {}).items():
        metrics[f"human/{metric}"] = float(score)

    return metrics


def answer_token_f1(answer: str, expected_answer: str) -> float:
    """Calculate lexical token F1; this is a reference-overlap proxy, not a judge."""
    answer_tokens = _tokens(answer)
    expected_tokens = _tokens(expected_answer)
    if not answer_tokens or not expected_tokens:
        return 0.0

    answer_counts: dict[str, int] = {}
    expected_counts: dict[str, int] = {}
    for token in answer_tokens:
        answer_counts[token] = answer_counts.get(token, 0) + 1
    for token in expected_tokens:
        expected_counts[token] = expected_counts.get(token, 0) + 1

    overlap = sum(
        min(count, expected_counts.get(token, 0)) for token, count in answer_counts.items()
    )
    precision = overlap / len(answer_tokens)
    recall = overlap / len(expected_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _is_abstention(answer: str) -> bool:
    normalized_answer = " ".join(_tokens(answer))
    normalized_abstention = " ".join(_tokens(_INSUFFICIENT_EVIDENCE_ANSWER))
    return normalized_answer == normalized_abstention or any(
        phrase in normalized_answer
        for phrase in (
            "insufficient evidence",
            "not enough information",
            "cannot answer from",
            "unable to answer from",
            "could not answer from",
        )
    )


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(text)]
