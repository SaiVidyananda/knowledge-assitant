import os
import sys
import types
import unittest
from unittest.mock import patch

from knowledge_assistant.embeddings import (
    CachedEmbeddingProvider,
    EmbeddingConfig,
    OpenRouterEmbeddingProvider,
    create_embedding_provider,
)


class EmbeddingProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = create_embedding_provider(
            EmbeddingConfig(provider="hash", model_name="test-hash-v1")
        )

    def test_document_vectors_are_stable_and_have_configured_width(self) -> None:
        vectors = self.provider.embed_documents(["alpha", "beta", "alpha"])

        self.assertEqual(len(vectors), 3)
        self.assertTrue(all(len(vector) == 384 for vector in vectors))
        self.assertEqual(vectors[0], vectors[2])

    def test_query_uses_the_document_embedding_space(self) -> None:
        query = self.provider.embed_query("alpha")
        document = self.provider.embed_documents(["alpha"])[0]

        self.assertEqual(query, document)

    def test_cache_reuses_vectors_for_duplicate_and_repeated_inputs(self) -> None:
        provider = CachedEmbeddingProvider(self.provider)

        vectors = provider.embed_documents(["alpha", "beta", "alpha"])
        repeated = provider.embed_documents(["alpha"])

        self.assertEqual(vectors[0], vectors[2])
        self.assertEqual(vectors[0], repeated[0])

    def test_factory_defaults_to_openrouter_provider(self) -> None:
        fake_openai = types.ModuleType("openai")

        class FakeClient:
            def __init__(self, **kwargs: str) -> None:
                self.options = kwargs

        fake_openai.OpenAI = FakeClient
        with (
            patch.dict(sys.modules, {"openai": fake_openai}),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
        ):
            provider = create_embedding_provider()

        self.assertIsInstance(provider, OpenRouterEmbeddingProvider)

    def test_default_model_comes_from_openrouter_environment_configuration(self) -> None:
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_MODEL": "provider/test-embedding",
                "OPENROUTER_API_KEY": "test-key",
            },
        ):
            config = EmbeddingConfig()

        self.assertEqual(config.model_name, "provider/test-embedding")

    def test_openrouter_embeddings_use_configured_model_and_batch_order(self) -> None:
        class FakeEmbeddings:
            def create(self, **kwargs: object) -> types.SimpleNamespace:
                self.request = kwargs
                return types.SimpleNamespace(
                    data=[
                        types.SimpleNamespace(index=1, embedding=[0.0, 1.0]),
                        types.SimpleNamespace(index=0, embedding=[1.0, 0.0]),
                    ]
                )

        fake_embeddings = FakeEmbeddings()

        class FakeClient:
            def __init__(self, **kwargs: str) -> None:
                self.options = kwargs
                self.embeddings = fake_embeddings

        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = FakeClient
        with (
            patch.dict(sys.modules, {"openai": fake_openai}),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
        ):
            provider = create_embedding_provider(
                EmbeddingConfig(model_name="openai/test-embedding", batch_size=2)
            )
            vectors = provider.embed_documents(["first", "second"])

        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(provider.dimension, 2)
        self.assertEqual(fake_embeddings.request["model"], "openai/test-embedding")


if __name__ == "__main__":
    unittest.main()
