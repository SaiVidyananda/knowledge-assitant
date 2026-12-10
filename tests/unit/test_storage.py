import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from knowledge_assistant.embeddings import (
    DeterministicEmbeddingProvider,
    EmbeddingConfig,
    create_embedding_provider,
)
from knowledge_assistant.ingestion.models import DocumentChunk, DocumentMetadata
from knowledge_assistant.storage import (
    ModelConfigurationMismatchError,
    PersistentFaissSqliteStore,
)


def make_chunk(
    chunk_id: str,
    document_id: str,
    text: str,
    *,
    version: str = "v1",
) -> DocumentChunk:
    metadata = DocumentMetadata(
        document_id=document_id,
        document_name=f"{document_id}.txt",
        document_version=version,
        source_path=f"{document_id}.txt",
        source_type="txt",
        content_hash=f"hash-{version}",
        ingestion_timestamp="2026-01-01T00:00:00Z",
    )
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=metadata,
        page_number=1,
        section="Overview",
    )


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.provider = create_embedding_provider(
            EmbeddingConfig(provider="hash", model_name="storage-test")
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_store_directory_uses_local_store_environment_setting(self) -> None:
        configured_path = self.directory / "configured-store"
        with patch.dict(os.environ, {"LOCAL_STORE_DIR": str(configured_path)}):
            with PersistentFaissSqliteStore(embedding_provider=self.provider) as store:
                self.assertEqual(store.directory, configured_path.resolve())

    def test_upsert_persists_chunks_and_supports_dense_and_keyword_search(self) -> None:
        chunks = [
            make_chunk("chunk-1", "doc-1", "E1002 timeout in payment service"),
            make_chunk("chunk-2", "doc-2", "Vector search architecture"),
        ]
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            self.assertEqual(store.upsert_chunks(chunks), 2)

            dense_results = store.search_dense("payment timeout", top_k=2)
            keyword_results = store.search_keyword("E1002", top_k=2)

            self.assertEqual(len(dense_results), 2)
            self.assertEqual(keyword_results[0].chunk.chunk_id, "chunk-1")
            self.assertEqual(store.document_count(), 2)
            self.assertEqual(store.chunk_count(), 2)

    def test_data_and_faiss_index_survive_reopening(self) -> None:
        chunk = make_chunk("chunk-1", "doc-1", "E1002 timeout in payment service")
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            store.upsert_chunks([chunk])

        with PersistentFaissSqliteStore(
            self.directory, embedding_provider=self.provider
        ) as reopened:
            results = reopened.search_keyword("payment", top_k=1)
            dense_results = reopened.search_dense("payment", top_k=1)

            self.assertEqual(results[0].chunk.text, chunk.text)
            self.assertEqual(dense_results[0].chunk.chunk_id, chunk.chunk_id)
            self.assertTrue((self.directory / "knowledge.sqlite3").exists())
            self.assertTrue((self.directory / "vectors.faiss").exists())

    def test_upserting_document_replaces_its_previous_version(self) -> None:
        old_chunk = make_chunk("chunk-old", "doc-1", "Old error", version="v1")
        new_chunk = make_chunk("chunk-new", "doc-1", "New error", version="v2")
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            store.upsert_chunks([old_chunk])
            store.upsert_chunks([new_chunk])

            self.assertEqual(store.document_count(), 1)
            self.assertEqual(store.chunk_count(), 1)
            results = store.search_keyword("Old OR New", top_k=5)

            self.assertEqual([result.chunk.chunk_id for result in results], ["chunk-new"])

    def test_metadata_filters_are_applied_to_dense_and_keyword_results(self) -> None:
        chunks = [
            make_chunk("allowed", "allowed-doc", "shared needle"),
            make_chunk("restricted", "restricted-doc", "shared needle"),
        ]
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            store.upsert_chunks(chunks)

            for results in (
                store.search_dense("needle", 5, {"document_id": "allowed-doc"}),
                store.search_keyword("needle", 5, {"document_id": "allowed-doc"}),
            ):
                self.assertEqual([result.chunk.chunk_id for result in results], ["allowed"])

    def test_hybrid_search_combines_dense_and_keyword_candidates(self) -> None:
        chunks = [
            make_chunk("exact-match", "doc-1", "E1002 payment timeout"),
            make_chunk("other", "doc-2", "vector retrieval basics"),
        ]
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            store.upsert_chunks(chunks)

            results = store.search_hybrid("E1002 payment", top_k=2)

            self.assertEqual(len(results), 2)
            self.assertEqual(results[0].rank, 1)
            self.assertIn("exact-match", [result.chunk.chunk_id for result in results])

    def test_delete_document_removes_keyword_and_dense_results(self) -> None:
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            store.upsert_chunks([make_chunk("chunk-1", "doc-1", "unique delete-me token")])

            self.assertTrue(store.delete_document("doc-1"))
            self.assertFalse(store.delete_document("doc-1"))
            self.assertEqual(store.search_keyword("delete-me"), [])
            self.assertEqual(store.search_dense("unique"), [])
            self.assertEqual(store.chunk_count(), 0)

    def test_opening_with_another_embedding_model_fails(self) -> None:
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            store.upsert_chunks([make_chunk("chunk-1", "doc-1", "model vector")])

        other_provider = DeterministicEmbeddingProvider(model_name="different-model")
        with self.assertRaises(ModelConfigurationMismatchError):
            PersistentFaissSqliteStore(self.directory, embedding_provider=other_provider)

    def test_unsupported_filter_field_fails_explicitly(self) -> None:
        with PersistentFaissSqliteStore(self.directory, embedding_provider=self.provider) as store:
            store.upsert_chunks([make_chunk("chunk-1", "doc-1", "some text")])

            with self.assertRaisesRegex(ValueError, "Unsupported metadata filter"):
                store.search_keyword("some", filters={"access_group": "private"})


if __name__ == "__main__":
    unittest.main()
