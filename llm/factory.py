"""Select an LLM provider from configuration."""

import os

from dotenv import load_dotenv

from llm.base import BaseLLMProvider, LLMConfigError
from llm.gemini_provider import GeminiProvider
from llm.groq_provider import GroqProvider
from llm.ollama_provider import OllamaProvider

SUPPORTED_PROVIDERS = ("groq", "gemini", "ollama")


def get_llm_provider(provider_name: str | None = None) -> BaseLLMProvider:
    """Return the provider named by provider_name or the LLM_PROVIDER environment variable.

    Groq is the default when LLM_PROVIDER is unset, because it is the primary
    provider. Set LLM_PROVIDER=gemini to keep using the existing Gemini account.
    """
    load_dotenv()
    selected = provider_name if provider_name is not None else os.getenv("LLM_PROVIDER")
    if not isinstance(selected, str) or not selected.strip():
        selected = "groq"
    selected = selected.strip().lower()

    if selected == "groq":
        return GroqProvider()
    if selected == "gemini":
        return GeminiProvider()
    if selected == "ollama":
        return OllamaProvider()

    raise LLMConfigError(
        f"Unknown LLM_PROVIDER={selected!r}. Supported values: {', '.join(SUPPORTED_PROVIDERS)}."
    )
