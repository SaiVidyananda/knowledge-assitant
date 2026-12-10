import unittest

from knowledge_assistant.embeddings import (
    CachedEmbeddingProvider,
    EmbeddingConfig,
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


if __name__ == "__main__":
    unittest.main()
