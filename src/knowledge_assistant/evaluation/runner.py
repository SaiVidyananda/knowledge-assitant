from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import mean
from time import perf_counter
from typing import Any

from knowledge_assistant.evaluation.datasets import EvaluationExample
from knowledge_assistant.evaluation.metrics import generation_metrics, retrieval_metrics
from knowledge_assistant.retrieval.models import RetrievalResult

Retriever = Callable[[str, int], Sequence[RetrievalResult]]
Generator = Callable[[str, Sequence[RetrievalResult]], Any]
_DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
HumanEvaluator = Callable[
    [EvaluationExample, Sequence[RetrievalResult], Any],
    Mapping[str, float],
]
_SUPPORTED_HUMAN_RATINGS = frozenset(
    {"correctness", "faithfulness", "answer_relevance", "citation_precision"}
)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    dataset_version: str
    top_k: int = 5
    parameters: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Experiment name must not be empty.")
        if not self.dataset_version.strip():
            raise ValueError("Dataset version must not be empty.")
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero.")


@dataclass(frozen=True, slots=True)
class ExperimentCaseResult:
    question_id: str
    metrics: Mapping[str, float]
    retrieval_seconds: float
    generation_seconds: float | None
    difficulty: str | None = None
    question_type: str | None = None


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    run_id: str | None
    metrics: Mapping[str, float]
    cases: tuple[ExperimentCaseResult, ...]


class ExperimentRunner:
    """Run a fixed evaluation dataset and optionally log the run to MLflow."""

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        experiment_name: str = "knowledge-assistant",
        log_to_mlflow: bool = True,
    ) -> None:
        if not experiment_name.strip():
            raise ValueError("experiment_name must not be empty.")
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._log_to_mlflow = log_to_mlflow

    def run(
        self,
        config: ExperimentConfig,
        dataset: Sequence[EvaluationExample],
        *,
        retriever: Retriever,
        generator: Generator | None = None,
        human_evaluator: HumanEvaluator | None = None,
    ) -> ExperimentResult:
        if not dataset:
            raise ValueError("Evaluation dataset must not be empty.")
        if human_evaluator is not None and generator is None:
            raise ValueError("human_evaluator requires a generator.")

        mlflow = self._load_mlflow() if self._log_to_mlflow else None
        if mlflow is not None:
            self._configure_mlflow(mlflow)

        cases: list[ExperimentCaseResult] = []
        run_context = mlflow.start_run(run_name=config.name) if mlflow is not None else _NoopRun()
        with run_context as active_run:
            if mlflow is not None:
                self._log_parameters(mlflow, config, dataset)

            for example in dataset:
                case_metrics: dict[str, float] = {}
                request_start = perf_counter()
                retrieval_start = perf_counter()
                results = list(retriever(example.question, config.top_k))
                retrieval_seconds = perf_counter() - retrieval_start
                case_metrics.update(retrieval_metrics(example, results, k=config.top_k))
                case_metrics["latency/retrieval_seconds"] = retrieval_seconds

                generation_seconds: float | None = None
                if generator is not None:
                    generation_start = perf_counter()
                    response = generator(example.question, results)
                    generation_seconds = perf_counter() - generation_start
                    human_ratings = (
                        human_evaluator(example, results, response)
                        if human_evaluator is not None
                        else None
                    )
                    _validate_human_ratings(human_ratings)
                    case_metrics.update(generation_metrics(example, response, human_ratings))
                    case_metrics["latency/generation_seconds"] = generation_seconds

                case_metrics["latency/total_seconds"] = perf_counter() - request_start
                cases.append(
                    ExperimentCaseResult(
                        question_id=example.question_id,
                        metrics=case_metrics,
                        retrieval_seconds=retrieval_seconds,
                        generation_seconds=generation_seconds,
                        difficulty=example.difficulty,
                        question_type=example.question_type,
                    )
                )

            aggregate = _aggregate_cases(cases)
            if mlflow is not None:
                mlflow.log_metrics(aggregate)
            run = getattr(active_run, "info", None)
            run_id = getattr(run, "run_id", None)

        return ExperimentResult(run_id=run_id, metrics=aggregate, cases=tuple(cases))

    def _load_mlflow(self) -> Any:
        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError(
                "MLflow logging requires the 'mlflow' package. "
                "Install the project's 'experimentation' extra."
            ) from exc
        return mlflow

    def _configure_mlflow(self, mlflow: Any) -> None:
        tracking_uri = (
            self._tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or _DEFAULT_TRACKING_URI
        )
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(self._experiment_name)

    @staticmethod
    def _log_parameters(
        mlflow: Any,
        config: ExperimentConfig,
        dataset: Sequence[EvaluationExample],
    ) -> None:
        params = {
            "experiment_name": config.name,
            "dataset_version": config.dataset_version,
            "dataset_size": len(dataset),
            "top_k": config.top_k,
            **(config.parameters or {}),
        }
        # Do not log questions, answers, or retrieved document text as MLflow params.
        mlflow.log_params({key: _parameter_value(value) for key, value in params.items()})


class _NoopRun:
    def __enter__(self) -> _NoopRun:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def _aggregate_cases(cases: Sequence[ExperimentCaseResult]) -> dict[str, float]:
    aggregate = _mean_metrics(cases)
    aggregate["dataset/example_count"] = float(len(cases))
    for dimension in ("difficulty", "question_type"):
        groups: dict[str, list[ExperimentCaseResult]] = {}
        for case in cases:
            category = getattr(case, dimension)
            if category is not None:
                groups.setdefault(_metric_category(category), []).append(case)
        for category, grouped_cases in groups.items():
            for metric, value in _mean_metrics(grouped_cases).items():
                aggregate[f"cohort/{dimension}/{category}/{metric}"] = value
    return aggregate


def _mean_metrics(cases: Sequence[ExperimentCaseResult]) -> dict[str, float]:
    metric_names = sorted({key for case in cases for key in case.metrics})
    return {
        metric_name: mean(
            case.metrics[metric_name] for case in cases if metric_name in case.metrics
        )
        for metric_name in metric_names
    }


def _metric_category(category: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", category.strip()).strip("_") or "unspecified"


def _parameter_value(value: Any) -> str | bool | int | float:
    if isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def _validate_human_ratings(ratings: Mapping[str, float] | None) -> None:
    for metric, score in (ratings or {}).items():
        if metric not in _SUPPORTED_HUMAN_RATINGS:
            raise ValueError(f"Unsupported human rating {metric!r}")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise ValueError(f"Human rating {metric!r} must be between 0 and 1.")
