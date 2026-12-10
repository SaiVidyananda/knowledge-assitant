import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from knowledge_assistant.evaluation import (
    EvaluationExample,
    ExperimentConfig,
    ExperimentRunner,
    answer_token_f1,
    generation_metrics,
    load_jsonl_dataset,
    retrieval_metrics,
)
from knowledge_assistant.generation import GenerationResponse, build_citations
from knowledge_assistant.ingestion.models import DocumentChunk, DocumentMetadata
from knowledge_assistant.retrieval.models import RetrievalResult


def make_result(chunk_id: str, document_id: str, text: str, rank: int) -> RetrievalResult:
    metadata = DocumentMetadata(
        document_id=document_id,
        document_name=f"{document_id}.txt",
        document_version="v1",
        source_path=f"{document_id}.txt",
        source_type="txt",
        content_hash="hash",
        ingestion_timestamp="2026-01-01T00:00:00Z",
    )
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=metadata,
        page_number=1,
        section=None,
    )
    return RetrievalResult(chunk=chunk, score=1 / rank, rank=rank)


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.examples = [
            EvaluationExample(
                question_id="q1",
                question="Where is the setting documented?",
                relevant_chunk_ids=("gold-1", "gold-2"),
                expected_answer="The setting is in the deployment guide.",
                difficulty="medium",
                question_type="factual",
            ),
            EvaluationExample(
                question_id="q2",
                question="What unsupported feature is present?",
                relevant_chunk_ids=(),
                expected_answer=None,
                answerable=False,
            ),
        ]

    def test_dataset_loader_parses_jsonl_and_rejects_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.jsonl"
            record = {
                "question_id": "q1",
                "question": "Question?",
                "relevant_chunk_ids": ["chunk-1"],
                "expected_answer": "Answer.",
                "difficulty": "medium",
                "question_type": "factual",
            }
            dataset_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            loaded = load_jsonl_dataset(dataset_path)

            self.assertEqual(loaded[0].relevant_chunk_ids, ("chunk-1",))
            self.assertEqual(loaded[0].difficulty, "medium")
            self.assertEqual(loaded[0].question_type, "factual")
            dataset_path.write_text(
                json.dumps(record) + "\n" + json.dumps(record) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate question_id"):
                load_jsonl_dataset(dataset_path)

    def test_retrieval_metrics_measure_recall_precision_mrr_and_ndcg(self) -> None:
        example = self.examples[0]
        results = [
            make_result("wrong", "doc-wrong", "unrelated", 1),
            make_result("gold-1", "doc-gold", "relevant", 2),
            make_result("gold-2", "doc-gold", "also relevant", 3),
        ]

        metrics = retrieval_metrics(example, results, k=3)

        self.assertEqual(metrics["retrieval/recall_at_3"], 1.0)
        self.assertAlmostEqual(metrics["retrieval/precision_at_3"], 2 / 3)
        self.assertEqual(metrics["retrieval/mrr"], 0.5)
        self.assertAlmostEqual(
            metrics["retrieval/ndcg_at_3"],
            (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3)),
        )

    def test_document_relevance_does_not_count_duplicate_chunks_as_extra_hits(self) -> None:
        example = EvaluationExample(
            question_id="doc-level",
            question="Question?",
            relevant_chunk_ids=(),
            relevant_document_ids=("doc-gold",),
            expected_answer="Answer.",
        )
        results = [
            make_result("chunk-a", "doc-gold", "first passage", 1),
            make_result("chunk-b", "doc-gold", "second passage", 2),
            make_result("chunk-c", "doc-other", "other passage", 3),
        ]

        metrics = retrieval_metrics(example, results, k=3)

        self.assertEqual(metrics["retrieval/recall_at_3"], 1.0)
        self.assertAlmostEqual(metrics["retrieval/precision_at_3"], 1 / 3)

    def test_answer_token_f1_is_a_multiset_overlap_score(self) -> None:
        score = answer_token_f1("blue blue car", "blue car")

        self.assertAlmostEqual(score, 0.8)

    def test_generation_metrics_include_citation_and_abstention_scores(self) -> None:
        expected = self.examples[0]
        response = GenerationResponse(
            answer="It is in the guide [S1].",
            citations=build_citations(
                [
                    make_result("gold-1", "doc-gold", "Evidence", 1),
                    make_result("wrong", "doc-wrong", "Other", 2),
                ][:1]
            ),
            invalid_citation_ids=("S9",),
        )

        metrics = generation_metrics(expected, response)

        self.assertEqual(metrics["citation/precision"], 1.0)
        self.assertEqual(metrics["citation/coverage"], 0.5)
        self.assertEqual(metrics["citation/invalid_count"], 1.0)
        self.assertEqual(metrics["abstention/correct"], 1.0)

    def test_runner_runs_retrieval_generation_and_aggregates_measurements(self) -> None:
        calls: list[tuple[str, int]] = []

        def retrieve(question: str, top_k: int) -> list[RetrievalResult]:
            calls.append((question, top_k))
            if question == self.examples[0].question:
                return [make_result("gold-1", "doc-gold", "deployment setting", 1)]
            return []

        def generate(question: str, _results: object) -> GenerationResponse:
            if question == self.examples[0].question:
                return GenerationResponse(
                    answer="The setting is in the deployment guide [S1].",
                    citations=build_citations(
                        [make_result("gold-1", "doc-gold", "deployment setting", 1)]
                    ),
                )
            return GenerationResponse(
                answer=(
                    "I could not find sufficient supporting information in the available "
                    "documents to answer this question confidently."
                ),
                citations=(),
            )

        result = ExperimentRunner(log_to_mlflow=False).run(
            ExperimentConfig(
                name="hybrid-baseline",
                dataset_version="v1",
                top_k=3,
                parameters={"retrieval_mode": "hybrid"},
            ),
            self.examples,
            retriever=retrieve,
            generator=generate,
            human_evaluator=lambda _example, _results, _response: {"faithfulness": 0.8},
        )

        self.assertEqual(len(result.cases), 2)
        self.assertIsNone(result.run_id)
        self.assertEqual(result.metrics["dataset/example_count"], 2.0)
        self.assertEqual(result.metrics["retrieval/recall_at_3"], 0.5)
        self.assertEqual(result.metrics["abstention/correct"], 1.0)
        self.assertEqual(result.metrics["human/faithfulness"], 0.8)
        self.assertEqual(
            result.metrics["cohort/difficulty/medium/retrieval/recall_at_3"],
            0.5,
        )
        self.assertEqual(len(calls), 2)

    def test_runner_can_log_parameters_and_metrics_to_mlflow(self) -> None:
        logged: dict[str, object] = {}
        fake_mlflow = types.ModuleType("mlflow")
        fake_mlflow.set_tracking_uri = lambda uri: logged.update(tracking_uri=uri)
        fake_mlflow.set_experiment = lambda name: logged.update(experiment_name=name)
        fake_mlflow.log_params = lambda params: logged.update(params=params)
        fake_mlflow.log_metrics = lambda metrics: logged.update(metrics=metrics)

        class RunContext:
            def __enter__(self) -> types.SimpleNamespace:
                return types.SimpleNamespace(info=types.SimpleNamespace(run_id="run-123"))

            def __exit__(self, *_: object) -> None:
                return None

        fake_mlflow.start_run = lambda run_name: logged.update(run_name=run_name) or RunContext()
        with patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            result = ExperimentRunner(
                tracking_uri="file:./mlruns",
                experiment_name="offline-evaluation",
            ).run(
                ExperimentConfig(
                    name="keyword-vs-hybrid",
                    dataset_version="gold-v1",
                    top_k=2,
                    parameters={"retrieval_mode": "keyword"},
                ),
                self.examples[:1],
                retriever=lambda _question, _top_k: [
                    make_result("gold-1", "doc-gold", "deployment setting", 1)
                ],
            )

        self.assertEqual(result.run_id, "run-123")
        self.assertEqual(logged["tracking_uri"], "file:./mlruns")
        self.assertEqual(logged["experiment_name"], "offline-evaluation")
        self.assertEqual(logged["run_name"], "keyword-vs-hybrid")
        self.assertNotIn("question", str(logged["params"]).lower())
        self.assertIn("retrieval/recall_at_2", logged["metrics"])

    def test_empty_dataset_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            ExperimentRunner(log_to_mlflow=False).run(
                ExperimentConfig(name="empty", dataset_version="v1"),
                [],
                retriever=lambda _question, _top_k: [],
            )

    def test_human_ratings_are_validated_and_logged_as_metrics(self) -> None:
        example = self.examples[0]
        result = ExperimentRunner(log_to_mlflow=False).run(
            ExperimentConfig(name="reviewed", dataset_version="v1"),
            [example],
            retriever=lambda _question, _top_k: [
                make_result("gold-1", "doc-gold", "deployment setting", 1)
            ],
            generator=lambda _question, _results: GenerationResponse(
                answer="The setting is in the deployment guide.",
                citations=(),
            ),
            human_evaluator=lambda _example, _results, _response: {
                "correctness": 0.75,
                "faithfulness": 1.0,
            },
        )

        self.assertEqual(result.metrics["human/correctness"], 0.75)
        self.assertEqual(result.metrics["human/faithfulness"], 1.0)

        with self.assertRaisesRegex(ValueError, "Unsupported human rating"):
            ExperimentRunner(log_to_mlflow=False).run(
                ExperimentConfig(name="invalid-review", dataset_version="v1"),
                [example],
                retriever=lambda _question, _top_k: [],
                generator=lambda _question, _results: GenerationResponse(
                    answer="answer",
                    citations=(),
                ),
                human_evaluator=lambda _example, _results, _response: {"invented_metric": 1.0},
            )


if __name__ == "__main__":
    unittest.main()
