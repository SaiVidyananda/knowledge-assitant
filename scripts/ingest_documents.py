from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence

from knowledge_assistant.embeddings import (
    EmbeddingConfig,
    EmbeddingError,
    create_embedding_provider,
)
from knowledge_assistant.ingestion.chunkers import ChunkingConfig
from knowledge_assistant.ingestion.errors import IngestionError
from knowledge_assistant.ingestion.indexing import ingest_and_index
from knowledge_assistant.storage import LocalStoreError, PersistentFaissSqliteStore


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest local documents and index them in FAISS + SQLite."
    )
    parser.add_argument("--input", required=True, help="A supported file or directory of files.")
    parser.add_argument("--store-dir", default=os.getenv("LOCAL_STORE_DIR"))
    parser.add_argument(
        "--embedding-provider",
        choices=("openrouter", "hash"),
        default="openrouter",
        help="Use OpenRouter for production embeddings or deterministic hash vectors offline.",
    )
    parser.add_argument("--embedding-model", default=os.getenv("EMBEDDING_MODEL"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.getenv("CHUNK_SIZE", "512")),
        help="Maximum whitespace-delimited tokens per chunk.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=int(os.getenv("CHUNK_OVERLAP", "64")),
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue indexing other documents when an individual document fails.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        chunking = ChunkingConfig(
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        embedding_config = EmbeddingConfig(
            provider=args.embedding_provider,
            model_name=args.embedding_model or EmbeddingConfig().model_name,
            batch_size=args.batch_size,
        )
        provider = create_embedding_provider(embedding_config)
        with PersistentFaissSqliteStore(
            args.store_dir,
            embedding_provider=provider,
        ) as store:
            result = ingest_and_index(
                args.input,
                store,
                chunking=chunking,
                continue_on_error=args.continue_on_error,
            )
            summary = {
                "source": result.source,
                "store_dir": str(store.directory),
                "embedding_model": provider.model_name,
                "discovered_chunks": result.discovered_chunks,
                "indexed_documents": result.indexed_documents,
                "indexed_chunks": result.indexed_chunks,
                "skipped_unchanged_documents": result.skipped_documents,
                "failed_documents": len(result.failures),
                "failures": [
                    {
                        "source_path": failure.source_path,
                        "error_type": failure.error_type,
                        "message": failure.message,
                    }
                    for failure in result.failures
                ],
            }
    except (
        EmbeddingError,
        IngestionError,
        LocalStoreError,
        OSError,
        ValueError,
    ) as exc:
        print(
            json.dumps(
                {"error": type(exc).__name__, "message": str(exc)},
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
