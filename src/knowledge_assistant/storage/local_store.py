from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from knowledge_assistant.embeddings.provider import EmbeddingProvider
from knowledge_assistant.ingestion.models import DocumentChunk, DocumentMetadata
from knowledge_assistant.retrieval.hybrid import reciprocal_rank_fusion
from knowledge_assistant.retrieval.models import RetrievalResult

_LOGGER = logging.getLogger(__name__)


class LocalStoreError(Exception):
    """Raised when the local FAISS/SQLite store cannot complete an operation."""


class ModelConfigurationMismatchError(LocalStoreError):
    """Raised when opening an index with a different embedding model."""


class VectorDimensionMismatchError(LocalStoreError):
    """Raised when vectors do not match the persisted FAISS index dimension."""


_TOKEN_PATTERN = re.compile(r"\b[^\W_][^\s]*\b", re.UNICODE)
_FILTER_COLUMNS = {
    "document_id": "d.document_id",
    "document_name": "d.document_name",
    "document_version": "d.document_version",
    "source_path": "d.source_path",
    "source_type": "d.source_type",
    "page_number": "c.page_number",
    "section": "c.section",
}


class PersistentFaissSqliteStore:
    """Local persistent vector and keyword store backed by FAISS and SQLite.

    SQLite is authoritative for documents, chunks, metadata, and vector bytes.
    The FAISS index is a rebuildable search structure saved beside the database.
    """

    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise LocalStoreError(
                "Local vector search requires faiss-cpu. Install the project's 'storage' extra."
            ) from exc

        self._faiss = faiss
        self._provider = embedding_provider
        configured_directory = directory or os.getenv("LOCAL_STORE_DIR", "data/local")
        self._directory = Path(configured_directory).expanduser().resolve()
        self._directory.mkdir(parents=True, exist_ok=True)
        self._database_path = self._directory / "knowledge.sqlite3"
        self._index_path = self._directory / "vectors.faiss"
        self._temporary_index_path = self._directory / "vectors.faiss.tmp"
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self._database_path,
            timeout=30,
            check_same_thread=False,
        )
        self._closed = False
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._initialize_schema()
        self._validate_model_name()
        self._index: Any | None = None
        self._dimension = self._stored_dimension()
        self._load_or_rebuild_index()

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def embedding_model(self) -> str:
        return self._provider.model_name

    def has_document_version(self, document_id: str, content_hash: str) -> bool:
        """Return whether this exact content version is already indexed."""
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                """
                SELECT content_hash
                FROM documents
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()
            return row is not None and row["content_hash"] == content_hash

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def __enter__(self) -> PersistentFaissSqliteStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Replace stored versions of documents and persist their vectors and chunks."""
        if not chunks:
            return 0

        document_metadata: dict[str, DocumentMetadata] = {}
        for chunk in chunks:
            current = document_metadata.setdefault(chunk.metadata.document_id, chunk.metadata)
            if current != chunk.metadata:
                raise ValueError(
                    f"Chunks for document {chunk.metadata.document_id!r} "
                    "have inconsistent metadata."
                )

        vectors = self._provider.embed_documents([chunk.text for chunk in chunks])
        if len(vectors) != len(chunks):
            raise LocalStoreError(
                f"Embedding provider returned {len(vectors)} vectors for {len(chunks)} chunks."
            )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise LocalStoreError("Embedding provider returned malformed vectors.")
        if not np.isfinite(matrix).all():
            raise LocalStoreError("Embedding provider returned non-finite vector values.")
        dimension = int(matrix.shape[1])
        if dimension == 0:
            raise VectorDimensionMismatchError("Embedding vectors cannot have zero dimensions.")

        with self._lock:
            self._ensure_open()
            self._validate_store_configuration(dimension)
            metadata = {
                document_id: document for document_id, document in document_metadata.items()
            }
            try:
                with self._connection:
                    self._set_meta("embedding_model", self._provider.model_name)
                    self._set_meta("dimension", str(dimension))
                    for document in metadata.values():
                        self._connection.execute(
                            "DELETE FROM documents WHERE document_id = ?",
                            (document.document_id,),
                        )
                        self._connection.execute(
                            """
                            INSERT INTO documents (
                                document_id, document_name, document_version, source_path,
                                source_type, content_hash, ingestion_timestamp
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                document.document_id,
                                document.document_name,
                                document.document_version,
                                document.source_path,
                                document.source_type,
                                document.content_hash,
                                document.ingestion_timestamp,
                            ),
                        )

                    for chunk, vector in zip(chunks, matrix, strict=True):
                        self._connection.execute(
                            """
                            INSERT INTO chunks (
                                chunk_id, document_id, text, page_number, section, embedding
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                chunk.chunk_id,
                                chunk.metadata.document_id,
                                chunk.text,
                                chunk.page_number,
                                chunk.section,
                                vector.tobytes(),
                            ),
                        )
                    self._increment_revision()
            except sqlite3.Error as exc:
                raise LocalStoreError(f"Could not persist chunks to SQLite: {exc}") from exc

            self._dimension = dimension
            self._rebuild_and_save_index()
        return len(chunks)

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and its chunks from SQLite and the derived vector index."""
        with self._lock:
            self._ensure_open()
            try:
                with self._connection:
                    cursor = self._connection.execute(
                        "DELETE FROM documents WHERE document_id = ?",
                        (document_id,),
                    )
                    deleted = cursor.rowcount > 0
                    if deleted:
                        self._increment_revision()
            except sqlite3.Error as exc:
                raise LocalStoreError(f"Could not delete document from SQLite: {exc}") from exc

            if deleted:
                self._rebuild_and_save_index()
            return deleted

    def search_dense(
        self,
        query: str,
        top_k: int = 10,
        filters: Mapping[str, object] | None = None,
    ) -> list[RetrievalResult]:
        """Search the FAISS index by cosine similarity, then apply metadata filters."""
        if top_k <= 0 or not query.strip():
            return []

        with self._lock:
            self._ensure_open()
            if self._index is None or self._index.ntotal == 0:
                return []

            vector = np.asarray([self._provider.embed_query(query)], dtype=np.float32)
            self._validate_query_vector(vector)
            self._faiss.normalize_L2(vector)
            scores, identifiers = self._index.search(vector, int(self._index.ntotal))
            rows = self._load_chunks_by_row_ids(
                [int(identifier) for identifier in identifiers[0] if identifier >= 0]
            )

            results: list[RetrievalResult] = []
            for score, identifier in zip(scores[0], identifiers[0], strict=True):
                row = rows.get(int(identifier))
                if row is None:
                    continue
                chunk = self._row_to_chunk(row)
                if not _matches_filters(chunk, filters):
                    continue
                results.append(
                    RetrievalResult(chunk=chunk, score=float(score), rank=len(results) + 1)
                )
                if len(results) >= top_k:
                    break
            return results

    def search_keyword(
        self,
        query: str,
        top_k: int = 10,
        filters: Mapping[str, object] | None = None,
    ) -> list[RetrievalResult]:
        """Search SQLite FTS5 for lexical matches with BM25 ranking."""
        if top_k <= 0:
            return []
        terms = _TOKEN_PATTERN.findall(query.casefold())
        if not terms:
            return []
        match_query = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)

        with self._lock:
            self._ensure_open()
            try:
                rows = self._connection.execute(
                    """
                    SELECT c.row_id, c.chunk_id, c.document_id, c.text, c.page_number,
                           c.section, d.document_name, d.document_version, d.source_path,
                           d.source_type, d.content_hash, d.ingestion_timestamp,
                           bm25(chunk_search) AS relevance
                    FROM chunk_search
                    JOIN chunks AS c ON c.row_id = chunk_search.rowid
                    JOIN documents AS d ON d.document_id = c.document_id
                    WHERE chunk_search MATCH ?
                    ORDER BY relevance ASC, c.row_id ASC
                    """,
                    (match_query,),
                ).fetchall()
            except sqlite3.Error as exc:
                raise LocalStoreError(f"SQLite full-text search failed: {exc}") from exc

            results: list[RetrievalResult] = []
            for row in rows:
                chunk = self._row_to_chunk(row)
                if not _matches_filters(chunk, filters):
                    continue
                results.append(
                    RetrievalResult(
                        chunk=chunk,
                        score=float(-row["relevance"]),
                        rank=len(results) + 1,
                    )
                )
                if len(results) >= top_k:
                    break
            return results

    def search_hybrid(
        self,
        query: str,
        top_k: int = 10,
        *,
        candidate_k: int = 50,
        rrf_k: int = 60,
        filters: Mapping[str, object] | None = None,
    ) -> list[RetrievalResult]:
        """Fuse dense and SQLite FTS5 results using reciprocal rank fusion."""
        if top_k <= 0 or candidate_k <= 0:
            return []
        dense_results = self.search_dense(query, candidate_k, filters)
        keyword_results = self.search_keyword(query, candidate_k, filters)
        return reciprocal_rank_fusion(
            [dense_results, keyword_results],
            k=rrf_k,
            top_k=top_k,
        )

    def document_count(self) -> int:
        with self._lock:
            self._ensure_open()
            return int(self._connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def chunk_count(self) -> int:
        with self._lock:
            self._ensure_open()
            return int(self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def _initialize_schema(self) -> None:
        try:
            with self._connection:
                self._connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS store_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS documents (
                        document_id TEXT PRIMARY KEY,
                        document_name TEXT NOT NULL,
                        document_version TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        ingestion_timestamp TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS chunks (
                        row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chunk_id TEXT NOT NULL UNIQUE,
                        document_id TEXT NOT NULL REFERENCES documents(document_id)
                            ON DELETE CASCADE,
                        text TEXT NOT NULL,
                        page_number INTEGER,
                        section TEXT,
                        embedding BLOB NOT NULL
                    );

                    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_search USING fts5(
                        chunk_id UNINDEXED,
                        text,
                        document_name
                    );

                    CREATE TRIGGER IF NOT EXISTS chunks_after_insert
                    AFTER INSERT ON chunks BEGIN
                        INSERT INTO chunk_search(rowid, chunk_id, text, document_name)
                        SELECT NEW.row_id, NEW.chunk_id, NEW.text, document_name
                        FROM documents WHERE document_id = NEW.document_id;
                    END;

                    CREATE TRIGGER IF NOT EXISTS chunks_after_delete
                    AFTER DELETE ON chunks BEGIN
                        DELETE FROM chunk_search WHERE rowid = OLD.row_id;
                    END;
                    """
                )
                self._set_meta("revision", self._get_meta("revision") or "0")
                self._set_meta("saved_revision", self._get_meta("saved_revision") or "-1")
        except sqlite3.Error as exc:
            raise LocalStoreError(f"Could not initialize local SQLite store: {exc}") from exc

    def _validate_model_name(self) -> None:
        with self._connection:
            stored_model = self._get_meta("embedding_model")
            if stored_model and stored_model != self._provider.model_name:
                raise ModelConfigurationMismatchError(
                    f"Store uses embedding model {stored_model!r}, but provider uses "
                    f"{self._provider.model_name!r}. Use a separate store or re-embed all data."
                )

    def _validate_store_configuration(self, dimension: int) -> None:
        stored_dimension = self._stored_dimension()
        if stored_dimension is not None and stored_dimension != dimension:
            raise VectorDimensionMismatchError(
                f"Store dimension is {stored_dimension}, received vectors of dimension "
                f"{dimension}. Re-embed into a new store."
            )
        stored_model = self._get_meta("embedding_model")
        if stored_model and stored_model != self._provider.model_name:
            raise ModelConfigurationMismatchError(
                f"Store uses embedding model {stored_model!r}, but provider uses "
                f"{self._provider.model_name!r}."
            )

    def _load_or_rebuild_index(self) -> None:
        if self._dimension is None:
            return

        revision = self._get_meta("revision") or "0"
        saved_revision = self._get_meta("saved_revision") or "-1"
        if self._index_path.exists() and revision == saved_revision:
            try:
                index = self._faiss.read_index(str(self._index_path))
                if index.d == self._dimension and index.ntotal == self.chunk_count():
                    self._index = index
                    return
            except (OSError, RuntimeError) as exc:
                _LOGGER.warning(
                    "Could not read the derived FAISS index at %s; rebuilding from SQLite: %s",
                    self._index_path,
                    exc,
                )

        self._rebuild_and_save_index()

    def _rebuild_and_save_index(self) -> None:
        dimension = self._stored_dimension()
        if dimension is None:
            self._index = None
            return

        base_index = self._faiss.IndexFlatIP(dimension)
        index = self._faiss.IndexIDMap2(base_index)
        rows = self._connection.execute(
            "SELECT row_id, embedding FROM chunks ORDER BY row_id"
        ).fetchall()
        if rows:
            identifiers = np.asarray([row["row_id"] for row in rows], dtype=np.int64)
            vectors = np.vstack(
                [np.frombuffer(row["embedding"], dtype=np.float32, count=dimension) for row in rows]
            ).copy()
            if vectors.shape != (len(rows), dimension) or not np.isfinite(vectors).all():
                raise LocalStoreError("Stored embedding data is malformed.")
            self._faiss.normalize_L2(vectors)
            index.add_with_ids(vectors, identifiers)

        self._index = index
        try:
            self._faiss.write_index(index, str(self._temporary_index_path))
            os.replace(self._temporary_index_path, self._index_path)
            with self._connection:
                self._set_meta("saved_revision", self._get_meta("revision") or "0")
        except (OSError, sqlite3.Error, RuntimeError) as exc:
            raise LocalStoreError(f"Could not save FAISS index: {exc}") from exc

    def _load_chunks_by_row_ids(self, identifiers: Sequence[int]) -> dict[int, sqlite3.Row]:
        rows: dict[int, sqlite3.Row] = {}
        for start in range(0, len(identifiers), 800):
            batch = identifiers[start : start + 800]
            if not batch:
                continue
            placeholders = ",".join("?" for _ in batch)
            fetched = self._connection.execute(
                f"""
                SELECT c.row_id, c.chunk_id, c.document_id, c.text, c.page_number,
                       c.section, d.document_name, d.document_version, d.source_path,
                       d.source_type, d.content_hash, d.ingestion_timestamp
                FROM chunks AS c
                JOIN documents AS d ON d.document_id = c.document_id
                WHERE c.row_id IN ({placeholders})
                """,
                batch,
            ).fetchall()
            rows.update({int(row["row_id"]): row for row in fetched})
        return rows

    def _row_to_chunk(self, row: sqlite3.Row) -> DocumentChunk:
        metadata = DocumentMetadata(
            document_id=row["document_id"],
            document_name=row["document_name"],
            document_version=row["document_version"],
            source_path=row["source_path"],
            source_type=row["source_type"],
            content_hash=row["content_hash"],
            ingestion_timestamp=row["ingestion_timestamp"],
        )
        return DocumentChunk(
            chunk_id=row["chunk_id"],
            text=row["text"],
            metadata=metadata,
            page_number=row["page_number"],
            section=row["section"],
        )

    def _validate_query_vector(self, vector: np.ndarray) -> None:
        if vector.ndim != 2 or vector.shape[0] != 1 or not np.isfinite(vector).all():
            raise LocalStoreError("Embedding provider returned a malformed query vector.")
        if vector.shape[1] != self._dimension:
            raise VectorDimensionMismatchError(
                f"Store dimension is {self._dimension}, query vector dimension is "
                f"{vector.shape[1]}."
            )

    def _stored_dimension(self) -> int | None:
        value = self._get_meta("dimension")
        return int(value) if value is not None else None

    def _get_meta(self, key: str) -> str | None:
        row = self._connection.execute(
            "SELECT value FROM store_meta WHERE key = ?",
            (key,),
        ).fetchone()
        return str(row["value"]) if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self._connection.execute(
            """
            INSERT INTO store_meta(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    def _increment_revision(self) -> None:
        revision = int(self._get_meta("revision") or "0") + 1
        self._set_meta("revision", str(revision))

    def _ensure_open(self) -> None:
        if self._closed:
            raise LocalStoreError("The local store is closed.")


def _matches_filters(
    chunk: DocumentChunk,
    filters: Mapping[str, object] | None,
) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if key not in _FILTER_COLUMNS:
            raise ValueError(f"Unsupported metadata filter field: {key}")
        if key in {
            "document_id",
            "document_name",
            "document_version",
            "source_path",
            "source_type",
        }:
            actual = getattr(chunk.metadata, key)
        else:
            actual = getattr(chunk, key)
        if isinstance(expected, (list, tuple, set, frozenset)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True
