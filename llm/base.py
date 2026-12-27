"""Shared types for AutoPilot AI language-model providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class LLMError(Exception):
    """Base error raised by every provider."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        code: int | None = None,
    ) -> None:
        self.provider = provider
        self.code = code
        super().__init__(message)


class LLMConfigError(LLMError):
    """Raised when a provider is selected without the settings it needs."""


class LLMAuthError(LLMError):
    """Raised when a provider rejects the configured credentials."""


class LLMQuotaError(LLMError):
    """Raised for quota or rate-limit responses.

    Callers must surface this immediately. These errors are not retried.
    """


class LLMTimeoutError(LLMError):
    """Raised when a provider request exceeds its timeout."""


class LLMConnectionError(LLMError):
    """Raised when a provider service cannot be reached."""


@dataclass
class LLMResponse:
    """Predictable result returned by every provider's generate() method."""

    text: str
    provider: str
    model: str
    raw: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def candidates(self) -> list[Any]:
        """Expose Gemini grounding candidates when the raw SDK response has them."""
        if self.raw is None:
            return []
        return list(getattr(self.raw, "candidates", None) or [])


class BaseLLMProvider(ABC):
    """Common provider interface. Subclasses implement generate()."""

    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Generate text from a prompt.

        Recognized keyword arguments:
        - messages: optional chat history. Each item is {"role", "content"}.
        - model: optional model override for this call.
        - temperature: optional sampling temperature.
        - json_mode: request a JSON object when the provider supports it.
        - google_search: request Gemini Google Search grounding when supported.
        - max_completion_tokens: optional positive int limit on generated tokens.
        - timeout: optional timeout override in seconds.
        """

    def resolve_model(self, kwargs: dict[str, Any]) -> str:
        override = kwargs.get("model")
        if isinstance(override, str) and override.strip():
            return override.strip()
        return self.model


def validate_max_completion_tokens(value: Any) -> int | None:
    """Validate an optional max_completion_tokens argument strictly."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LLMConfigError(
            f"max_completion_tokens must be a positive integer, got {value!r}."
        )
    return value


def build_messages(prompt: str, messages: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    """Normalize a prompt or chat history into role/content messages."""
    if messages is None:
        text = prompt if isinstance(prompt, str) else ""
        if not text.strip():
            raise LLMError("Prompt cannot be empty.")
        return [{"role": "user", "content": text}]

    normalized: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise LLMError("Each message must be a dictionary with 'role' and 'content'.")

        role = message.get("role", "user")
        if role == "model":
            role = "assistant"
        if role not in {"system", "user", "assistant"}:
            role = "user"

        content = message.get("content")
        if content is None and isinstance(message.get("parts"), list) and message["parts"]:
            part = message["parts"][0]
            if isinstance(part, dict):
                content = part.get("text", "")
        if not isinstance(content, str):
            content = "" if content is None else str(content)

        normalized.append({"role": role, "content": content})

    if not any(item["content"].strip() for item in normalized):
        raise LLMError("Prompt cannot be empty.")
    return normalized
