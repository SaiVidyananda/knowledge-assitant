from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EvaluationExample:
    question_id: str
    question: str
    relevant_chunk_ids: tuple[str, ...]
    relevant_document_ids: tuple[str, ...] = ()
    expected_answer: str | None = None
    answerable: bool = True
    difficulty: str | None = None
    question_type: str | None = None

    def __post_init__(self) -> None:
        if not self.question_id.strip():
            raise ValueError("question_id must not be empty")
        if not self.question.strip():
            raise ValueError(f"Question {self.question_id!r} must not be empty")
        if self.answerable and not self.relevant_chunk_ids and not self.relevant_document_ids:
            raise ValueError(
                f"Answerable question {self.question_id!r} must identify relevant chunks "
                "or documents."
            )
        if self.answerable and not self.expected_answer:
            raise ValueError(
                f"Answerable question {self.question_id!r} must include expected_answer."
            )
        if not self.answerable and (self.relevant_chunk_ids or self.relevant_document_ids):
            raise ValueError(
                f"Unanswerable question {self.question_id!r} cannot declare relevant evidence."
            )
        if self.difficulty is not None and not isinstance(self.difficulty, str):
            raise ValueError("difficulty must be a string or null")
        if self.question_type is not None and not isinstance(self.question_type, str):
            raise ValueError("question_type must be a string or null")


def load_jsonl_dataset(path: str | Path) -> list[EvaluationExample]:
    """Load a validated JSON Lines evaluation dataset."""
    dataset_path = Path(path).expanduser()
    examples: list[EvaluationExample] = []
    seen_question_ids: set[str] = set()

    try:
        with dataset_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    example = _parse_example(record)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid evaluation record at {dataset_path}:{line_number}: {exc}"
                    ) from exc
                if example.question_id in seen_question_ids:
                    raise ValueError(
                        f"Duplicate question_id {example.question_id!r} at "
                        f"{dataset_path}:{line_number}"
                    )
                seen_question_ids.add(example.question_id)
                examples.append(example)
    except OSError as exc:
        raise OSError(f"Could not read evaluation dataset {dataset_path}: {exc}") from exc

    if not examples:
        raise ValueError(f"Evaluation dataset {dataset_path} is empty.")
    return examples


def _parse_example(record: object) -> EvaluationExample:
    if not isinstance(record, dict):
        raise TypeError("each JSON Lines entry must be an object")

    question_id = record["question_id"]
    question = record["question"]
    relevant_chunk_ids = record.get("relevant_chunk_ids", [])
    relevant_document_ids = record.get("relevant_document_ids", [])
    expected_answer = record.get("expected_answer")
    answerable = record.get("answerable", True)
    difficulty = record.get("difficulty")
    question_type = record.get("question_type")

    if not isinstance(question_id, str) or not isinstance(question, str):
        raise TypeError("question_id and question must be strings")
    if not isinstance(relevant_chunk_ids, list) or not all(
        isinstance(item, str) for item in relevant_chunk_ids
    ):
        raise TypeError("relevant_chunk_ids must be an array of strings")
    if not isinstance(relevant_document_ids, list) or not all(
        isinstance(item, str) for item in relevant_document_ids
    ):
        raise TypeError("relevant_document_ids must be an array of strings")
    if expected_answer is not None and not isinstance(expected_answer, str):
        raise TypeError("expected_answer must be a string or null")
    if not isinstance(answerable, bool):
        raise TypeError("answerable must be a boolean")
    if difficulty is not None and not isinstance(difficulty, str):
        raise TypeError("difficulty must be a string or null")
    if question_type is not None and not isinstance(question_type, str):
        raise TypeError("question_type must be a string or null")
    return EvaluationExample(
        question_id=question_id,
        question=question,
        relevant_chunk_ids=tuple(relevant_chunk_ids),
        relevant_document_ids=tuple(relevant_document_ids),
        expected_answer=expected_answer,
        answerable=answerable,
        difficulty=difficulty,
        question_type=question_type,
    )
