import re
from collections.abc import Sequence
from dataclasses import dataclass

from knowledge_assistant.retrieval.models import RetrievalResult

_CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


@dataclass(frozen=True, slots=True)
class Citation:
    source_id: str
    chunk_id: str
    document_id: str
    document_name: str
    document_version: str
    source_path: str
    page_number: int | None
    section: str | None
    excerpt: str


@dataclass(frozen=True, slots=True)
class CitationValidation:
    citation_ids: tuple[str, ...]
    invalid_citation_ids: tuple[str, ...]


def build_citations(results: Sequence[RetrievalResult]) -> tuple[Citation, ...]:
    """Assign stable-in-response source labels and resolve them from retrieval metadata."""
    citations: list[Citation] = []
    seen_chunks: set[str] = set()

    for result in results:
        chunk = result.chunk
        if chunk.chunk_id in seen_chunks:
            continue
        seen_chunks.add(chunk.chunk_id)
        citations.append(
            Citation(
                source_id=f"S{len(citations) + 1}",
                chunk_id=chunk.chunk_id,
                document_id=chunk.metadata.document_id,
                document_name=chunk.metadata.document_name,
                document_version=chunk.metadata.document_version,
                source_path=chunk.metadata.source_path,
                page_number=chunk.page_number,
                section=chunk.section,
                excerpt=chunk.text,
            )
        )

    return tuple(citations)


def validate_citations(answer: str, citations: Sequence[Citation]) -> CitationValidation:
    """Separate citation labels backed by retrieved sources from invented labels."""
    valid_ids = {citation.source_id for citation in citations}
    seen_valid: set[str] = set()
    invalid: list[str] = []

    for source_id in _CITATION_PATTERN.findall(answer):
        if source_id in valid_ids:
            seen_valid.add(source_id)
        elif source_id not in invalid:
            invalid.append(source_id)

    cited_in_source_order = tuple(
        citation.source_id for citation in citations if citation.source_id in seen_valid
    )
    return CitationValidation(
        citation_ids=cited_in_source_order,
        invalid_citation_ids=tuple(invalid),
    )
