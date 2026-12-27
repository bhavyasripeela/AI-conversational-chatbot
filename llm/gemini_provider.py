"""Gemini provider adapted to the common AutoPilot AI interface.

The SDK's default HTTP options retry 429 responses. This provider sets
HttpRetryOptions.attempts to 1 (the same setting chatbot.py already uses)
and does not add its own retry loop. Quota errors are raised once.
"""

import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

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

# Same default the working chatbot and planner already use when GEMINI_MODEL is unset.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_MS = 60_000


def build_genai_client(api_key: str, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> genai.Client:
    """Build a Gemini client that does not retry inside the SDK."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


class GeminiProvider(BaseLLMProvider):
    """Existing Gemini generateContent integration behind generate()."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        client: Any = None,
    ) -> None:
        if api_key is None or model is None:
            load_dotenv()
        if api_key is None:
            api_key = os.getenv("GEMINI_API_KEY")
        if not isinstance(api_key, str) or not api_key.strip():
            raise LLMConfigError(
                "GEMINI_API_KEY not found. Add it to your .env file, "
                "or set LLM_PROVIDER to groq or ollama.",
                provider=self.name,
            )

        resolved_model = model if model is not None else os.getenv("GEMINI_MODEL")
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            resolved_model = DEFAULT_GEMINI_MODEL

        super().__init__(model=resolved_model.strip())
        self.timeout_ms = timeout_ms
        self._api_key = api_key.strip()
        self._client = client if client is not None else build_genai_client(self._api_key, timeout_ms)

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        messages = build_messages(prompt, kwargs.get("messages"))
        model = self.resolve_model(kwargs)
        contents = _to_gemini_contents(messages)

        config_kwargs: dict[str, Any] = {}
        temperature = kwargs.get("temperature")
        if temperature is not None:
            config_kwargs["temperature"] = temperature
        if kwargs.get("json_mode"):
            config_kwargs["response_mime_type"] = "application/json"
        if kwargs.get("google_search"):
            config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        max_completion_tokens = validate_max_completion_tokens(kwargs.get("max_completion_tokens"))
        if max_completion_tokens is not None:
            config_kwargs["max_output_tokens"] = max_completion_tokens

        request: dict[str, Any] = {"model": model, "contents": contents}
        if config_kwargs:
            request["config"] = types.GenerateContentConfig(**config_kwargs)

        try:
            response = self._client.models.generate_content(**request)
        except errors.APIError as exc:
            raise _translate_api_error(exc) from exc
        except Exception as exc:
            raise _translate_unexpected(exc) from exc

        text = getattr(response, "text", None)
        metadata: dict[str, Any] = {}
        if kwargs.get("google_search"):
            metadata["grounding_supported"] = True

        return LLMResponse(
            text=text if isinstance(text, str) else "",
            provider=self.name,
            model=model,
            raw=response,
            metadata=metadata,
        )


def _to_gemini_contents(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        text = message["content"]
        if role == "assistant":
            role = "model"
        elif role == "system":
            role = "user"
            text = f"System: {text}"
        if role not in {"user", "model"}:
            role = "user"
        contents.append({"role": role, "parts": [{"text": text}]})
    return contents


def _translate_api_error(exc: errors.APIError) -> LLMError:
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "")
    message = getattr(exc, "message", None) or str(exc)

    if code == 429 or "RESOURCE_EXHAUSTED" in status.upper():
        return LLMQuotaError(
            f"Gemini quota exhausted ({code} {status}). The request was not retried. "
            "Wait for the quota to reset, or set LLM_PROVIDER=groq in your .env file. "
            f"Details: {message}",
            provider="gemini",
            code=429,
        )
    if code in {401, 403} or "UNAUTHENTICATED" in status.upper() or "PERMISSION_DENIED" in status.upper():
        return LLMAuthError(
            f"Gemini rejected the API key ({code} {status}). "
            f"Check GEMINI_API_KEY in your .env file. Details: {message}",
            provider="gemini",
            code=code if isinstance(code, int) else None,
        )
    return LLMError(
        f"Gemini API error ({code} {status}): {message}",
        provider="gemini",
        code=code if isinstance(code, int) else None,
    )


def _translate_unexpected(exc: Exception) -> LLMError:
    error_name = type(exc).__name__
    lowered = error_name.lower()
    if "timeout" in lowered:
        return LLMTimeoutError(
            f"Gemini request timed out ({error_name}): {exc}",
            provider="gemini",
        )
    if "connect" in lowered:
        return LLMConnectionError(
            f"Could not reach the Gemini API ({error_name}): {exc}",
            provider="gemini",
        )
    return LLMError(
        f"Unexpected Gemini error ({error_name}): {exc}",
        provider="gemini",
    )
