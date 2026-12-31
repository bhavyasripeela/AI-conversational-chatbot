"""Core interfaces and data types for AutoPilot AI agent adapters."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from orchestration.types import TaskStatus, USABLE_STATUSES

_SECRET_PATTERNS = (
    # Common provider API key prefixes (Groq, OpenAI-style, Gemini/Google, Anthropic).
    re.compile(r"\b(?:gsk_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{12,})"),
    # Bearer tokens in HTTP errors.
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    # Generic key/token assignments such as api_key=... or token: ...
    re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|secret|password)\s*[=:]\s*)([^\s,;'\"]+)"),
)


def sanitize_error_message(message: str) -> str:
    """Redact common secret patterns from error text while keeping useful context."""
    cleaned = message
    cleaned = _SECRET_PATTERNS[0].sub("[REDACTED_KEY]", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub(r"\1[REDACTED_TOKEN]", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", cleaned)
    return cleaned


@dataclass
class ExecutionContext:
    """Runtime dependencies and metadata supplied to an agent adapter."""

    provider: Any = None
    model: str | None = None
    dependency_results: dict[int, AgentResult] = field(default_factory=dict)
    search_provider: Any = None
    page_extractor: Any = None
    search_backend: str | None = None
    use_web_search: bool | None = None
    workspace_root: str | Path | None = None
    approval_handler: Any = None
    execution_policy: Any = None
    memory_context: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Structured outcome returned by any registered agent adapter."""

    task_id: int
    agent_name: str
    status: TaskStatus
    summary: str = ""
    output: dict[str, Any] | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    source_urls: list[str] = field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_usable(self) -> bool:
        """Return True when downstream tasks may depend on this result."""
        return self.status in USABLE_STATUSES


@runtime_checkable
class Agent(Protocol):
    """Minimal contract implemented by every agent adapter."""

    name: str

    def execute(self, task: dict[str, Any], context: ExecutionContext) -> AgentResult:
        """Execute a single planner task dictionary and return an AgentResult."""
        ...
