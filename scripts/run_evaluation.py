from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

from knowledge_assistant.embeddings import EmbeddingConfig, create_embedding_provider
from knowledge_assistant.evaluation import (
    ExperimentConfig,
    ExperimentRunner,
    load_jsonl_dataset,
)
from knowledge_assistant.storage import PersistentFaissSqliteStore


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate local RAG retrieval/generation settings and log to MLflow."
    )
    parser.add_argument("--dataset", required=True, help="Version-controlled JSONL benchmark.")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--experiment-name", default="knowledge-assistant")
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--retrieval-mode",
        choices=("dense", "keyword", "hybrid"),
        default="hybrid",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--human-review", action="store_true")
    parser.add_argument("--embedding-model", default=os.getenv("EMBEDDING_MODEL"))
    parser.add_argument("--generation-model", default=os.getenv("GENERATION_MODEL"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    if args.top_k <= 0 or args.candidate_k <= 0:
        raise ValueError("--top-k and --candidate-k must be greater than zero.")

    dataset = load_jsonl_dataset(args.dataset)
    if args.human_review and args.retrieval_only:
        raise ValueError("--human-review requires generation; remove --retrieval-only.")

    embedding_config = EmbeddingConfig(
        model_name=args.embedding_model or EmbeddingConfig().model_name
    )
    provider = create_embedding_provider(embedding_config)
    with PersistentFaissSqliteStore(embedding_provider=provider) as store:
        if args.retrieval_mode == "dense":

            def retrieve(question: str, top_k: int):
                return store.search_dense(question, top_k)
        elif args.retrieval_mode == "keyword":

            def retrieve(question: str, top_k: int):
                return store.search_keyword(question, top_k)
        else:

            def retrieve(question: str, top_k: int):
                return store.search_hybrid(
                    question,
                    top_k,
                    candidate_k=args.candidate_k,
                    rrf_k=args.rrf_k,
                )

        generator = None
        if not args.retrieval_only:
            from knowledge_assistant.generation import GenerationConfig, GroundedGenerator

            generation_config = GenerationConfig(
                model_name=args.generation_model or GenerationConfig().model_name
            )
            generator = GroundedGenerator(generation_config)

        config = ExperimentConfig(
            name=args.run_name,
            dataset_version=args.dataset_version,
            top_k=args.top_k,
            parameters={
                "retrieval_mode": args.retrieval_mode,
                "candidate_k": args.candidate_k,
                "rrf_k": args.rrf_k,
                "embedding_model": provider.model_name,
                "generation_model": (
                    "disabled" if generator is None else generation_config.model_name
                ),
            },
        )
        result = ExperimentRunner(
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
        ).run(
            config,
            dataset,
            retriever=retrieve,
            generator=None if generator is None else generator.generate,
            human_evaluator=_interactive_review if args.human_review else None,
        )

    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "metrics": result.metrics,
                "evaluated_examples": len(result.cases),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _interactive_review(example, _results, response) -> dict[str, float]:
    print(f"\nQuestion: {example.question}")
    print(f"Generated answer:\n{response.answer}")
    if response.citations:
        print("Resolved citations:")
        for citation in response.citations:
            print(f"- [{citation.source_id}] {citation.document_name}")

    ratings: dict[str, float] = {}
    for metric in ("correctness", "faithfulness", "answer_relevance", "citation_precision"):
        while True:
            value = input(f"Rate {metric} from 0 to 1 (blank to skip): ").strip()
            if not value:
                break
            try:
                score = float(value)
            except ValueError:
                print("Enter a number between 0 and 1.")
                continue
            if not 0 <= score <= 1:
                print("Enter a number between 0 and 1.")
                continue
            ratings[metric] = score
            break
    return ratings


if __name__ == "__main__":
    raise SystemExit(main())
