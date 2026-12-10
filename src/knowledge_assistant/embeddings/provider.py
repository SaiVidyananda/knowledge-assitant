from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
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
    provider: str = "openrouter"
    model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
    )
    batch_size: int = 32
    api_key: str | None = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY"))
    base_url: str | None = field(default_factory=lambda: os.getenv("OPENROUTER_BASE_URL"))

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")


def create_embedding_provider(config: EmbeddingConfig | None = None) -> EmbeddingProvider:
    """Create an embedding provider without importing optional dependencies eagerly."""
    options = config or EmbeddingConfig()
    provider_name = options.provider.lower().strip().replace("_", "-")

    if provider_name == "openrouter":
        return OpenRouterEmbeddingProvider(
            model_name=options.model_name,
            batch_size=options.batch_size,
            api_key=options.api_key,
            base_url=options.base_url,
        )
    if provider_name in {"hash", "deterministic"}:
        return DeterministicEmbeddingProvider(
            model_name=options.model_name,
            dimension=384,
        )

    raise EmbeddingProviderUnavailableError(
        f"Unknown embedding provider '{options.provider}'. Supported providers: openrouter, hash."
    )


class OpenRouterEmbeddingProvider:
    """Remote embeddings through OpenRouter's embeddings endpoint."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise EmbeddingProviderUnavailableError(
                "OpenRouter embeddings require the 'openai' package. "
                "Install the project's 'openrouter' extra."
            ) from exc

        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise EmbeddingProviderUnavailableError(
                "OPENROUTER_API_KEY or EmbeddingConfig.api_key is required."
            )

        self._client = OpenAI(
            api_key=key,
            base_url=base_url or os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1",
        )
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

        if len(result) != len(texts):
            raise EmbeddingError(
                f"Embedding provider returned {len(result)} vectors for {len(texts)} inputs."
            )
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
