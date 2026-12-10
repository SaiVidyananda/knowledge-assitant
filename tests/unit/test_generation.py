import sys
import types
import unittest
from unittest.mock import patch

from knowledge_assistant.generation import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    ContextBuilder,
    GenerationConfig,
    GenerationError,
    GroundedGenerator,
    create_chat_model,
)
from knowledge_assistant.ingestion.models import DocumentChunk, DocumentMetadata
from knowledge_assistant.retrieval.models import RetrievalResult


def make_result(
    chunk_id: str,
    text: str,
    *,
    score: float,
    source_path: str | None = None,
) -> RetrievalResult:
    metadata = DocumentMetadata(
        document_id=f"doc-{chunk_id}",
        document_name=f"{chunk_id}.txt",
        document_version="version-1",
        source_path=source_path or f"{chunk_id}.txt",
        source_type="txt",
        content_hash="content-hash",
        ingestion_timestamp="2026-01-01T00:00:00Z",
    )
    return RetrievalResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            text=text,
            metadata=metadata,
            page_number=2,
            section="Operations",
        ),
        score=score,
        rank=1,
    )


class FakeChatModel:
    def __init__(self, content: str) -> None:
        self.content = content
        self.messages: list[object] | None = None
        self.calls = 0

    def invoke(self, messages: list[object]) -> types.SimpleNamespace:
        self.calls += 1
        self.messages = messages
        return types.SimpleNamespace(content=self.content)


class GenerationTests(unittest.TestCase):
    def test_context_is_bounded_deduplicated_and_prioritized(self) -> None:
        low_priority = make_result("low", "Low priority evidence", score=0.1)
        high_priority = make_result("high", "High priority evidence " * 2, score=0.9)
        duplicate = make_result("duplicate", "Low priority evidence", score=0.5)

        context = ContextBuilder(max_characters=170).build([low_priority, duplicate, high_priority])

        self.assertLessEqual(len(context.text), 170)
        self.assertIn("[S1] high.txt", context.text)
        self.assertEqual(len(context.documents), 2)
        self.assertEqual(context.documents[0].chunk_id, "high")

    def test_context_filter_excludes_unauthorized_results(self) -> None:
        allowed = make_result("allowed", "Allowed evidence", score=0.9)
        restricted = make_result("restricted", "Private evidence", score=1.0)
        builder = ContextBuilder(
            chunk_filter=lambda result: result.chunk.metadata.document_id == "doc-allowed"
        )

        context = builder.build([restricted, allowed])

        self.assertIn("Allowed evidence", context.text)
        self.assertNotIn("Private evidence", context.text)

    def test_generator_resolves_only_citations_from_retrieved_metadata(self) -> None:
        model = FakeChatModel("The service uses a queue [S1]. Unsupported claim [S9].")
        results = [
            make_result("lower", "Other detail.", score=0.2),
            make_result("higher", "The service uses a queue.", score=0.9),
        ]

        response = GroundedGenerator(chat_model=model).generate("How does it work?", results)

        self.assertEqual(response.answer, "The service uses a queue [S1]. Unsupported claim [S9].")
        self.assertEqual([citation.chunk_id for citation in response.citations], ["higher"])
        self.assertEqual(response.citations[0].source_path, "higher.txt")
        self.assertEqual(response.invalid_citation_ids, ("S9",))
        self.assertEqual(model.calls, 1)

    def test_empty_evidence_returns_insufficient_evidence_without_model_call(self) -> None:
        model = FakeChatModel("should not be used")

        response = GroundedGenerator(chat_model=model).generate("Question?", [])

        self.assertEqual(response.answer, INSUFFICIENT_EVIDENCE_ANSWER)
        self.assertEqual(response.citations, ())
        self.assertEqual(model.calls, 0)

    def test_empty_question_is_rejected(self) -> None:
        generator = GroundedGenerator(chat_model=FakeChatModel("answer"))

        with self.assertRaises(ValueError):
            generator.generate("  ", [])

    def test_empty_model_response_is_explicit_error(self) -> None:
        generator = GroundedGenerator(chat_model=FakeChatModel(" "))

        with self.assertRaises(GenerationError):
            generator.generate("Question?", [make_result("one", "Evidence", score=1.0)])

    def test_generation_config_requires_model_name(self) -> None:
        with self.assertRaises(ValueError):
            GenerationConfig(model_name="")

    def test_factory_uses_langchain_openai_with_openrouter_settings(self) -> None:
        captured: dict[str, object] = {}
        fake_module = types.ModuleType("langchain_openai")

        class FakeChatOpenAI:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)

        fake_module.ChatOpenAI = FakeChatOpenAI
        with patch.dict(sys.modules, {"langchain_openai": fake_module}):
            create_chat_model(
                GenerationConfig(
                    model_name="provider/model",
                    api_key="test-key",
                    base_url="https://openrouter.ai/api/v1",
                    max_tokens=50,
                )
            )

        self.assertEqual(captured["model"], "provider/model")
        self.assertEqual(captured["api_key"], "test-key")
        self.assertEqual(captured["base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(captured["max_tokens"], 50)


if __name__ == "__main__":
    unittest.main()
