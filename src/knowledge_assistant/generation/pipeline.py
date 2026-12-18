from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from knowledge_assistant.generation.citations import (
    Citation,
    build_citations,
    validate_citations,
)
from knowledge_assistant.generation.context import ContextBuilder
from knowledge_assistant.generation.llm_provider import (
    GenerationConfig,
    GenerationError,
    create_chat_model,
)
from knowledge_assistant.generation.prompts import build_grounding_messages
from knowledge_assistant.retrieval.models import RetrievalResult

INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find sufficient supporting information in the available documents "
    "to answer this question confidently."
)


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    answer: str
    citations: tuple[Citation, ...]
    invalid_citation_ids: tuple[str, ...] = ()


class GroundedGenerator:
    """Generate an answer from retrieved evidence and resolve citations from metadata."""

    def __init__(
        self,
        config: GenerationConfig | None = None,
        *,
        chat_model: Any | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        self._chat_model = chat_model if chat_model is not None else create_chat_model(config)
        self._context_builder = context_builder or ContextBuilder()

    def generate(
        self,
        question: str,
        results: Sequence[RetrievalResult],
    ) -> GenerationResponse:
        if not question.strip():
            raise ValueError("question must not be empty")

        context = self._context_builder.build(results)
        results_by_chunk_id = {result.chunk.chunk_id: result for result in results}
        citations = build_citations(
            [
                results_by_chunk_id[document.chunk_id]
                for document in context.documents
                if document.chunk_id in results_by_chunk_id
            ]
        )
        if not context.documents:
            return GenerationResponse(answer=INSUFFICIENT_EVIDENCE_ANSWER, citations=())

        messages = build_grounding_messages(context.text, question.strip())
        try:
            response = self._chat_model.invoke(messages)
        except Exception as exc:
            raise GenerationError(f"OpenRouter answer generation failed: {exc}") from exc

        answer = _message_text(response)
        validation = validate_citations(answer, citations)
        resolved_citations = tuple(
            citation for citation in citations if citation.source_id in validation.citation_ids
        )
        return GenerationResponse(
            answer=answer,
            citations=resolved_citations,
            invalid_citation_ids=validation.invalid_citation_ids,
        )


def _message_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if isinstance(content, str):
        answer = content.strip()
    elif isinstance(content, list):
        answer = "".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ).strip()
    else:
        answer = ""

    if not answer:
        raise GenerationError("The generation model returned an empty answer.")
    return answer
