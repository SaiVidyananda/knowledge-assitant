import json
import os
import sys
import types
import unittest
from unittest.mock import patch

from knowledge_assistant.embeddings import EmbeddingConfig, create_embedding_provider
from knowledge_assistant.ingestion.models import DocumentChunk, DocumentMetadata
from knowledge_assistant.retrieval import (
    BM25Retriever,
    DenseRetriever,
    IdentityReranker,
    OpenRouterReranker,
    QueryTransformer,
    RetrievalResult,
    filter_retrieval_results,
    reciprocal_rank_fusion,
)


def make_chunk(chunk_id: str, text: str, source_type: str = "txt") -> DocumentChunk:
    metadata = DocumentMetadata(
        document_id=chunk_id,
        document_name=f"{chunk_id}.{source_type}",
        document_version="test-version",
        source_path=f"{chunk_id}.{source_type}",
        source_type=source_type,
        content_hash="test-hash",
        ingestion_timestamp="2026-01-01T00:00:00Z",
    )
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=metadata,
        page_number=1,
        section=None,
    )


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            make_chunk("one", "Retrieval uses exact identifiers and error codes", "txt"),
            make_chunk("two", "Architecture deployment and vector search", "pdf"),
            make_chunk("three", "Error code E1002 indicates a timeout", "txt"),
        ]

    def test_bm25_finds_exact_identifier(self) -> None:
        retriever = BM25Retriever(self.chunks)

        results = retriever.retrieve("E1002", top_k=2)

        self.assertEqual(results[0].chunk.chunk_id, "three")

    def test_dense_retriever_uses_provider_embeddings(self) -> None:
        provider = create_embedding_provider(
            EmbeddingConfig(provider="hash", model_name="test-hash-v1")
        )
        vectors = provider.embed_documents([chunk.text for chunk in self.chunks])
        retriever = DenseRetriever(self.chunks, vectors, provider)

        results = retriever.retrieve("timeout", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertTrue(all(result.chunk in self.chunks for result in results))

    def test_rrf_fuses_ranked_lists_and_limits_results(self) -> None:
        bm25 = BM25Retriever(self.chunks).retrieve("error", top_k=3)
        provider = create_embedding_provider(EmbeddingConfig(provider="hash"))
        dense = DenseRetriever(
            self.chunks,
            provider.embed_documents([chunk.text for chunk in self.chunks]),
            provider,
        ).retrieve("error", top_k=3)

        fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=2)

        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0].rank, 1)

    def test_metadata_filters_are_applied_before_context(self) -> None:
        bm25 = BM25Retriever(self.chunks)
        results = bm25.retrieve("timeout", top_k=3)

        filtered = filter_retrieval_results(results, {"source_type": "txt"})

        self.assertTrue(all(result.chunk.metadata.source_type == "txt" for result in filtered))

    def test_query_expansion_preserves_original_query(self) -> None:
        transformer = QueryTransformer(expansion_terms={"error": ("failure",)})

        transformed = transformer.transform("error code")

        self.assertEqual(transformed.original_query, "error code")
        self.assertEqual(transformed.queries[0], "error code")
        self.assertIn("error code failure", transformed.queries)

    def test_identity_reranker_keeps_top_candidates(self) -> None:
        results = BM25Retriever(self.chunks).retrieve("error", top_k=3)

        reranked = IdentityReranker().rerank("error", results, top_k=2)

        self.assertEqual(len(reranked), 2)
        self.assertEqual(reranked[0].rank, 1)

    def test_openrouter_reranker_orders_candidates_from_model_scores(self) -> None:
        completion = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {
                                "scores": [
                                    {"index": 0, "score": 0.1},
                                    {"index": 1, "score": 0.9},
                                ]
                            }
                        )
                    )
                )
            ]
        )

        class FakeCompletions:
            def create(self, **kwargs: object) -> types.SimpleNamespace:
                self.request = kwargs
                return completion

        fake_completions = FakeCompletions()
        fake_openai = types.ModuleType("openai")

        class FakeClient:
            def __init__(self, **kwargs: str) -> None:
                self.options = kwargs
                self.chat = types.SimpleNamespace(
                    completions=fake_completions,
                )

        fake_openai.OpenAI = FakeClient
        with (
            patch.dict(sys.modules, {"openai": fake_openai}),
            patch.dict(
                os.environ,
                {
                    "OPENROUTER_API_KEY": "test-key",
                    "RERANKER_MODEL": "openai/test-reranker",
                },
            ),
        ):
            reranker = OpenRouterReranker()
            reranked = reranker.rerank(
                "architecture",
                [
                    RetrievalResult(chunk=self.chunks[0], score=0.4, rank=1),
                    RetrievalResult(chunk=self.chunks[1], score=0.3, rank=2),
                ],
            )

        self.assertEqual(reranked[0].chunk.chunk_id, "two")
        self.assertEqual(reranked[0].score, 0.9)
        self.assertEqual(fake_completions.request["model"], "openai/test-reranker")


if __name__ == "__main__":
    unittest.main()
