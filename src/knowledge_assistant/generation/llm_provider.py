import os
from dataclasses import dataclass, field
from typing import Any


class GenerationError(Exception):
    """Raised when grounded answer generation cannot complete."""


class GenerationProviderUnavailableError(GenerationError):
    """Raised when configuration or optional LangChain dependencies are missing."""


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    model_name: str = field(default_factory=lambda: os.getenv("GENERATION_MODEL", ""))
    api_key: str | None = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY"))
    base_url: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    )
    temperature: float = 0.0
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        if not self.model_name:
            raise ValueError("GENERATION_MODEL or GenerationConfig.model_name is required.")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")


def create_chat_model(config: GenerationConfig | None = None) -> Any:
    """Create a LangChain chat model routed to OpenRouter's OpenAI-compatible API."""
    options = config or GenerationConfig()
    if not options.api_key:
        raise GenerationProviderUnavailableError(
            "OPENROUTER_API_KEY or GenerationConfig.api_key is required."
        )

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise GenerationProviderUnavailableError(
            "LangChain OpenRouter generation requires 'langchain-openai'. "
            "Install the project's 'generation' extra."
        ) from exc

    return ChatOpenAI(
        model=options.model_name,
        api_key=options.api_key,
        base_url=options.base_url,
        temperature=options.temperature,
        max_tokens=options.max_tokens,
    )
