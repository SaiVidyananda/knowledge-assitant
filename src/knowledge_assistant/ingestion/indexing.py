from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from knowledge_assistant.embeddings import EmbeddingError
from knowledge_assistant.ingestion.chunkers import ChunkingConfig
from knowledge_assistant.ingestion.models import DocumentChunk
from knowledge_assistant.ingestion.pipeline import DocumentFailure, ingest_path
from knowledge_assistant.storage import LocalStoreError, PersistentFaissSqliteStore


@dataclass(frozen=True, slots=True)
class IndexingResult:
    source: str
    discovered_chunks: int
    indexed_documents: int
    indexed_chunks: int
    skipped_documents: int
    failures: tuple[DocumentFailure, ...]


def ingest_and_index(
    source: str | Path,
    store: PersistentFaissSqliteStore,
    *,
    chunking: ChunkingConfig | None = None,
    continue_on_error: bool = False,
) -> IndexingResult:
    """Parse and chunk source files, then persist embeddings and metadata locally."""
    ingestion = ingest_path(
        source,
        chunking=chunking,
        continue_on_error=continue_on_error,
    )
    chunks_by_document: dict[str, list[DocumentChunk]] = defaultdict(list)
    for chunk in ingestion.chunks:
        chunks_by_document[chunk.metadata.document_id].append(chunk)

    indexed_documents = 0
    indexed_chunks = 0
    skipped_documents = 0
    failures = list(ingestion.failures)

    for chunks in chunks_by_document.values():
        metadata = chunks[0].metadata
        if store.has_document_version(metadata.document_id, metadata.content_hash):
            skipped_documents += 1
            continue

        try:
            indexed_chunks += store.upsert_chunks(chunks)
            indexed_documents += 1
        except (EmbeddingError, LocalStoreError, OSError, ValueError) as exc:
            if not continue_on_error:
                raise
            failures.append(
                DocumentFailure(
                    source_path=metadata.source_path,
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )

    return IndexingResult(
        source=str(Path(source).expanduser()),
        discovered_chunks=len(ingestion.chunks),
        indexed_documents=indexed_documents,
        indexed_chunks=indexed_chunks,
        skipped_documents=skipped_documents,
        failures=tuple(failures),
    )
