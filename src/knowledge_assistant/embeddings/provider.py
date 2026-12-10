from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class EmbeddingError(Exception):
    """Base error for embedding provider failures."""


class EmbeddingProviderUnavailableError(EmbeddingError):
    """Raised when a provider or its optional dependency is unavailable."""


class EmbeddingDimensionMismatchError(EmbeddingError):
    """Raised when an embedding provider returns vectors of an unexpected width."""


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int:
        """Number of values in each returned embedding."""

    @property
    def model_name(self) -> str:
        """Stable name used to identify the embedding model and vector space."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks for indexing."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a query using the same preprocessing and model as documents."""


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    provider: str = "sentence-transformer"
    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    api_key: str | None = None
    api_base: str | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")


def create_embedding_provider(config: EmbeddingConfig | None = None) -> EmbeddingProvider:
    """Create an embedding provider without importing optional dependencies eagerly."""
    options = config or EmbeddingConfig()
    provider_name = options.provider.lower().strip().replace("_", "-")

    if provider_name in {"sentence-transformer", "sentence-transformers", "local"}:
        return SentenceTransformerEmbeddingProvider(
            model_name=options.model_name,
            batch_size=options.batch_size,
        )
    if provider_name in {"openai", "hosted"}:
        return OpenAIEmbeddingProvider(
            model_name=options.model_name,
            batch_size=options.batch_size,
            api_key=options.api_key,
            api_base=options.api_base,
        )
    if provider_name in {"hash", "deterministic"}:
        return DeterministicEmbeddingProvider(
            model_name=options.model_name,
            dimension=384,
        )

    raise EmbeddingProviderUnavailableError(
        f"Unknown embedding provider '{options.provider}'. "
        "Supported providers: sentence-transformer, openai, hash."
    )


class SentenceTransformerEmbeddingProvider:
    """Local embedding provider backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingProviderUnavailableError(
                "sentence-transformers is required for local embeddings. "
                "Install the 'sentence-transformers' package."
            ) from exc

        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingProviderUnavailableError(
                f"Could not load sentence-transformer model '{model_name}': {exc}"
            ) from exc

        self._model_name = model_name
        self._batch_size = batch_size

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _validate_vectors(vectors.tolist(), self.dimension)

    def embed_query(self, text: str) -> list[float]:
        vector = self.embed_documents([text])[0] if text else []
        return vector


class OpenAIEmbeddingProvider:
    """Hosted embedding provider backed by an OpenAI-compatible API."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise EmbeddingProviderUnavailableError(
                "OpenAI-compatible embeddings require the 'openai' package."
            ) from exc

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise EmbeddingProviderUnavailableError(
                "OPENAI_API_KEY or EmbeddingConfig.api_key is required for OpenAI embeddings."
            )

        base_url = api_base or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
        self._client = OpenAI(api_key=key, base_url=base_url)
        self._model_name = model_name
        self._batch_size = batch_size
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            raise EmbeddingError(
                "Embedding dimension is unavailable until the provider returns one embedding."
            )
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        result: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                response = self._client.embeddings.create(
                    model=self._model_name,
                    input=batch,
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                result.extend([item.embedding for item in ordered])
        except Exception as exc:
            raise EmbeddingError(f"Embedding provider request failed: {exc}") from exc

        if not result:
            return []
        width = len(result[0])
        if any(len(vector) != width for vector in result):
            raise EmbeddingDimensionMismatchError(
                "Embedding provider returned inconsistent vector dimensions."
            )
        self._dimension = width
        return _validate_vectors(result, width)

    def embed_query(self, text: str) -> list[float]:
        if not text:
            return []
        vectors = self.embed_documents([text])
        return vectors[0]


class DeterministicEmbeddingProvider:
    """Stable test and local-development provider; not suitable for semantic retrieval."""

    def __init__(self, model_name: str = "deterministic-v1", dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than zero")
        self._model_name = model_name
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_text(text)

    def _embed_text(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector: list[float] = []
        while len(vector) < self._dimension:
            block = hashlib.sha256(digest + str(len(vector)).encode("ascii")).digest()
            vector.extend((byte - 127.5) / 127.5 for byte in block)
        return vector[: self._dimension]


class CachedEmbeddingProvider:
    """In-memory cache around an embedding provider, keyed by model and input text."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider
        self._document_cache: dict[str, list[float]] = {}
        self._query_cache: dict[str, list[float]] = {}

    @property
    def dimension(self) -> int:
        return self._provider.dimension

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        missing: list[str] = []
        missing_keys: list[str] = []
        seen_missing: set[str] = set()
        for text in texts:
            key = self._cache_key(text)
            if key not in self._document_cache and key not in seen_missing:
                missing.append(text)
                missing_keys.append(key)
                seen_missing.add(key)

        if missing:
            vectors = self._provider.embed_documents(missing)
            if len(vectors) != len(missing):
                raise EmbeddingDimensionMismatchError(
                    "Embedding provider returned a different number of vectors than inputs."
                )
            for key, vector in zip(missing_keys, vectors, strict=True):
                self._document_cache[key] = vector

        return [self._document_cache[self._cache_key(text)] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        key = self._cache_key(text)
        if key not in self._query_cache:
            self._query_cache[key] = self._provider.embed_query(text)
        return self._query_cache[key]

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\0{text}".encode()).hexdigest()


def _validate_vectors(vectors: Sequence[Sequence[float]], dimension: int) -> list[list[float]]:
    for vector in vectors:
        if len(vector) != dimension:
            raise EmbeddingDimensionMismatchError(
                f"Expected embedding dimension {dimension}, received {len(vector)}."
            )
    return [list(vector) for vector in vectors]
