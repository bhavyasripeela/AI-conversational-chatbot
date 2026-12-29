"""Optional local Ollama provider.

Ollama does not need to be installed or running for AutoPilot AI to start.
Selecting LLM_PROVIDER=ollama raises a clear connection error if the local
HTTP service is unreachable. This module uses the standard library only.
"""

import json
import os
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv

from llm.base import (
    BaseLLMProvider,
    LLMConfigError,
    LLMConnectionError,
    LLMError,
    LLMQuotaError,
    LLMResponse,
    LLMTimeoutError,
    build_messages,
    validate_max_completion_tokens,
)

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_SECONDS = 120.0


class OllamaProvider(BaseLLMProvider):
    """POST /api/chat against a local Ollama server."""

    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        think: bool = False,
    ) -> None:
        if model is None or host is None:
            load_dotenv()
        if model is None:
            model = os.getenv("OLLAMA_MODEL")
        if not isinstance(model, str) or not model.strip():
            raise LLMConfigError(
                "OLLAMA_MODEL is not set. Add the name of a model you have pulled "
                "in Ollama to your .env file.",
                provider=self.name,
            )

        if host is None:
            host = os.getenv("OLLAMA_HOST", DEFAULT_HOST)
        if not isinstance(host, str) or not host.strip():
            host = DEFAULT_HOST

        if not isinstance(think, bool):
            raise LLMConfigError(
                f"think must be a boolean, got {think!r}.",
                provider=self.name,
            )

        super().__init__(model=model.strip())
        self.host = host.strip().rstrip("/")
        self.timeout = timeout
        self.think = think

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        messages = build_messages(prompt, kwargs.get("messages"))
        model = self.resolve_model(kwargs)
        think = kwargs.get("think", self.think)
        if not isinstance(think, bool):
            raise LLMConfigError(
                f"think must be a boolean, got {think!r}.",
                provider=self.name,
            )
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": think,
        }
        options: dict[str, Any] = {}
        temperature = kwargs.get("temperature")
        if temperature is not None:
            options["temperature"] = temperature
        max_completion_tokens = validate_max_completion_tokens(kwargs.get("max_completion_tokens"))
        if max_completion_tokens is not None:
            options["num_predict"] = max_completion_tokens
        if options:
            payload["options"] = options
        if kwargs.get("json_mode"):
            payload["format"] = "json"

        timeout = kwargs.get("timeout", self.timeout)
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            timeout = self.timeout

        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            raise self._translate_http(exc, model) from exc
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"Ollama request to {self.host} timed out after {timeout:.0f}s.",
                provider=self.name,
            ) from exc
        except urllib.error.URLError as exc:
            raise self._translate_url_error(exc) from exc
        except OSError as exc:
            raise LLMConnectionError(self._unavailable_message(exc), provider=self.name) from exc

        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMError(
                f"Ollama returned a response that was not valid JSON: {exc}",
                provider=self.name,
            ) from exc

        message = body.get("message") if isinstance(body, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        text = content if isinstance(content, str) else ""
        done_reason = body.get("done_reason") if isinstance(body, dict) else None
        if (
            isinstance(done_reason, str)
            and done_reason.strip().lower() == "length"
            and not text.strip()
        ):
            thinking = message.get("thinking") if isinstance(message, dict) else None
            if isinstance(thinking, str) and thinking.strip():
                raise LLMError(
                    f"Ollama model {model!r} reached the token limit (done_reason='length') "
                    "while generating thinking output, leaving message content empty. "
                    "Increase max_completion_tokens or disable thinking mode (think=False).",
                    provider=self.name,
                )
            raise LLMError(
                f"Ollama model {model!r} reached the token limit (done_reason='length') "
                "and returned empty message content. Increase max_completion_tokens.",
                provider=self.name,
            )

        metadata: dict[str, Any] = {}
        if kwargs.get("google_search"):
            metadata["grounding_supported"] = False

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            raw=body,
            metadata=metadata,
        )

    def _translate_http(self, exc: urllib.error.HTTPError, model: str) -> LLMError:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except OSError:
            detail = ""
        if exc.code == 429:
            return LLMQuotaError(
                "Ollama returned HTTP 429. The request was not retried.",
                provider=self.name,
                code=429,
            )
        if exc.code == 404:
            return LLMError(
                f"Ollama could not find model {model!r}. "
                "Pull it locally or change OLLAMA_MODEL. "
                f"Details: {detail or exc.reason}",
                provider=self.name,
                code=404,
            )
        return LLMError(
            f"Ollama request failed (HTTP {exc.code}): {detail or exc.reason}",
            provider=self.name,
            code=exc.code,
        )

    def _translate_url_error(self, exc: urllib.error.URLError) -> LLMError:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
            return LLMTimeoutError(
                f"Ollama request to {self.host} timed out.",
                provider=self.name,
            )
        return LLMConnectionError(self._unavailable_message(reason), provider=self.name)

    def _unavailable_message(self, detail: object) -> str:
        return (
            f"Ollama is not available at {self.host}. "
            "The local service is optional, so the rest of AutoPilot AI does not need it. "
            "Start Ollama and try again, or set LLM_PROVIDER to groq or gemini. "
            f"Details: {detail}"
        )
