"""Groq provider. Primary remote backend for AutoPilot AI."""

import os
from typing import Any

from dotenv import load_dotenv

from llm.base import (
    BaseLLMProvider,
    LLMAuthError,
    LLMConfigError,
    LLMConnectionError,
    LLMError,
    LLMQuotaError,
    LLMResponse,
    LLMTimeoutError,
    build_messages,
    validate_max_completion_tokens,
)

# Production Groq model id documented at https://console.groq.com/docs/models
# and used by the official Groq Python SDK examples. Override with GROQ_MODEL.
# Older Llama 3 ids were shut down for developer-tier accounts in 2026.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_TIMEOUT_SECONDS = 60.0


class GroqProvider(BaseLLMProvider):
    """Chat completions through the official Groq SDK."""

    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: Any = None,
    ) -> None:
        if api_key is None or model is None:
            load_dotenv()
        if api_key is None:
            api_key = os.getenv("GROQ_API_KEY")
        if not isinstance(api_key, str) or not api_key.strip():
            raise LLMConfigError(
                "GROQ_API_KEY not found. Add it to your .env file, "
                "or set LLM_PROVIDER to gemini or ollama.",
                provider=self.name,
            )

        resolved_model = model if model is not None else os.getenv("GROQ_MODEL")
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            resolved_model = DEFAULT_GROQ_MODEL

        super().__init__(model=resolved_model.strip())
        self.timeout = timeout
        self._api_key = api_key.strip()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from groq import Groq
        except ImportError as exc:
            raise LLMConfigError(
                "The groq package is not installed. Install it with: pip install groq",
                provider=self.name,
            ) from exc
        # max_retries=0: the SDK otherwise retries HTTP 429 on its own.
        self._client = Groq(
            api_key=self._api_key,
            timeout=self.timeout,
            max_retries=0,
        )
        return self._client

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        messages = build_messages(prompt, kwargs.get("messages"))
        model = self.resolve_model(kwargs)
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        temperature = kwargs.get("temperature")
        if temperature is not None:
            request["temperature"] = temperature
        if kwargs.get("json_mode"):
            request["response_format"] = {"type": "json_object"}
        max_completion_tokens = validate_max_completion_tokens(kwargs.get("max_completion_tokens"))
        if max_completion_tokens is not None:
            request["max_completion_tokens"] = max_completion_tokens

        client = self._get_client()
        timeout = kwargs.get("timeout", self.timeout)
        try:
            if timeout != self.timeout and hasattr(client, "with_options"):
                completion = client.with_options(timeout=timeout).chat.completions.create(**request)
            else:
                completion = client.chat.completions.create(**request)
        except LLMError:
            raise
        except Exception as exc:
            raise self._translate(exc) from exc

        choices = getattr(completion, "choices", None) or []
        if not choices:
            raise LLMError("Groq returned no completion choices.", provider=self.name)
        content = getattr(getattr(choices[0], "message", None), "content", None)
        text = content if isinstance(content, str) else ""

        metadata: dict[str, Any] = {}
        if kwargs.get("google_search"):
            metadata["grounding_supported"] = False

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            raw=completion,
            metadata=metadata,
        )

    def _translate(self, exc: Exception) -> LLMError:
        status_code = getattr(exc, "status_code", None)
        error_name = type(exc).__name__

        if error_name == "APITimeoutError" or "timeout" in error_name.lower():
            return LLMTimeoutError(
                f"Groq request timed out after {self.timeout:.0f}s.",
                provider=self.name,
            )
        if status_code == 429 or error_name == "RateLimitError":
            return LLMQuotaError(
                "Groq rate limit reached (HTTP 429). The request was not retried. "
                "Wait before trying again, or switch LLM_PROVIDER.",
                provider=self.name,
                code=429,
            )
        if status_code in {401, 403} or error_name == "AuthenticationError":
            return LLMAuthError(
                "Groq rejected the API key. Check GROQ_API_KEY in your .env file.",
                provider=self.name,
                code=status_code if isinstance(status_code, int) else None,
            )
        if error_name == "APIConnectionError" or "connect" in error_name.lower():
            return LLMConnectionError(
                f"Could not reach the Groq API: {exc}",
                provider=self.name,
            )
        if isinstance(status_code, int):
            message = str(exc)
            lowered = message.lower()
            if status_code == 413 or "request too large" in lowered or "tokens per minute" in lowered:
                return LLMError(
                    "Groq request exceeded the model's tokens-per-minute (TPM) limit "
                    "(HTTP 413 request_too_large). Reduce evidence context or "
                    f"max_completion_tokens. Details: {message}",
                    provider=self.name,
                    code=413,
                )
            if (
                status_code == 400
                and "json_validate_failed" in lowered
                and "max completion tokens" in lowered
            ):
                return LLMError(
                    "Groq hit the completion-token limit before generating valid JSON "
                    "(HTTP 400 json_validate_failed). Try a shorter report_length or a "
                    f"higher max_completion_tokens budget. Details: {message}",
                    provider=self.name,
                    code=status_code,
                )
            return LLMError(
                f"Groq API error ({status_code}): {message}",
                provider=self.name,
                code=status_code,
            )
        return LLMError(
            f"Unexpected Groq error ({error_name}): {exc}",
            provider=self.name,
        )
