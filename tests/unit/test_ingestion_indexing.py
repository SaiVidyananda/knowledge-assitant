import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from knowledge_assistant.embeddings import (
    DeterministicEmbeddingProvider,
)
from knowledge_assistant.ingestion.indexing import ingest_and_index
from knowledge_assistant.storage import PersistentFaissSqliteStore


class CountingEmbeddingProvider:
    def __init__(self) -> None:
        self._provider = DeterministicEmbeddingProvider(model_name="indexing-test")
        self.document_embedding_calls = 0

    @property
    def dimension(self) -> int:
        return self._provider.dimension

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_embedding_calls += 1
        return self._provider.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._provider.embed_query(text)


class IngestionIndexingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "documents"
        self.source.mkdir()
        self.store_directory = self.root / "store"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_ingest_and_index_skips_unchanged_content_before_embedding(self) -> None:
        source_file = self.source / "guide.txt"
        source_file.write_text("A local knowledge assistant stores useful facts.", encoding="utf-8")
        provider = CountingEmbeddingProvider()

        with PersistentFaissSqliteStore(
            self.store_directory,
            embedding_provider=provider,
        ) as store:
            first = ingest_and_index(self.source, store)
            second = ingest_and_index(self.source, store)

            self.assertEqual(first.indexed_documents, 1)
            self.assertGreater(first.indexed_chunks, 0)
            self.assertEqual(second.indexed_documents, 0)
            self.assertEqual(second.skipped_documents, 1)
            self.assertEqual(provider.document_embedding_calls, 1)

            source_file.write_text(
                "The changed guide contains replacement facts.",
                encoding="utf-8",
            )
            changed = ingest_and_index(self.source, store)

            self.assertEqual(changed.indexed_documents, 1)
            self.assertEqual(changed.skipped_documents, 0)
            self.assertEqual(store.document_count(), 1)
            self.assertEqual(store.search_keyword("assistant", top_k=5), [])
            self.assertTrue(store.search_keyword("replacement", top_k=5))

    def test_cli_indexes_with_local_hash_embeddings_and_prints_json(self) -> None:
        (self.source / "readme.txt").write_text("CLI indexing works locally.", encoding="utf-8")
        project_root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [
                sys.executable,
                str(project_root / "scripts" / "ingest_documents.py"),
                "--input",
                str(self.source),
                "--embedding-provider",
                "hash",
                "--embedding-model",
                "cli-test",
                "--store-dir",
                str(self.store_directory),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

        summary = json.loads(result.stdout)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(summary["indexed_documents"], 1)
        self.assertEqual(summary["failed_documents"], 0)
        self.assertEqual(summary["embedding_model"], "cli-test")
        self.assertTrue((self.store_directory / "knowledge.sqlite3").exists())


if __name__ == "__main__":
    unittest.main()
