from collections.abc import Callable, Sequence
from dataclasses import dataclass

from knowledge_assistant.retrieval.models import RetrievalResult

ChunkFilter = Callable[[RetrievalResult], bool]


@dataclass(frozen=True, slots=True)
class ContextDocument:
    source_id: str
    chunk_id: str
    text: str
    document_name: str
    page_number: int | None
    section: str | None


@dataclass(frozen=True, slots=True)
class AssembledContext:
    text: str
    documents: tuple[ContextDocument, ...]


class ContextBuilder:
    """Build bounded, deduplicated evidence context with source labels."""

    def __init__(
        self,
        max_characters: int = 16_000,
        chunk_filter: ChunkFilter | None = None,
    ) -> None:
        if max_characters <= 0:
            raise ValueError("max_characters must be greater than zero")
        self._max_characters = max_characters
        self._chunk_filter = chunk_filter

    def build(self, results: Sequence[RetrievalResult]) -> AssembledContext:
        selected = [
            result for result in results if self._chunk_filter is None or self._chunk_filter(result)
        ]
        selected.sort(key=lambda result: (-result.score, result.rank, result.chunk.chunk_id))

        passages: list[str] = []
        documents: list[ContextDocument] = []
        seen_chunks: set[str] = set()
        seen_text: set[str] = set()
        used_characters = 0

        for result in selected:
            chunk = result.chunk
            normalized_text = " ".join(chunk.text.split())
            if not normalized_text or chunk.chunk_id in seen_chunks or normalized_text in seen_text:
                continue

            source_id = f"S{len(documents) + 1}"
            page = f", page {chunk.page_number}" if chunk.page_number is not None else ""
            section = f", section {chunk.section}" if chunk.section else ""
            header = f"[{source_id}] {chunk.metadata.document_name}{page}{section}\n"
            separator = "\n\n" if passages else ""
            available_text = self._max_characters - used_characters - len(separator) - len(header)
            if available_text <= 0:
                break

            excerpt = normalized_text[:available_text].rstrip()
            if not excerpt:
                break
            passage = f"{header}{excerpt}"
            passages.append(passage)
            used_characters += len(separator) + len(passage)
            seen_chunks.add(chunk.chunk_id)
            seen_text.add(normalized_text)
            documents.append(
                ContextDocument(
                    source_id=source_id,
                    chunk_id=chunk.chunk_id,
                    text=excerpt,
                    document_name=chunk.metadata.document_name,
                    page_number=chunk.page_number,
                    section=chunk.section,
                )
            )
            if len(excerpt) < len(normalized_text):
                break

        return AssembledContext(text="\n\n".join(passages), documents=tuple(documents))
