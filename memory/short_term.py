"""In-memory short-term sliding-window conversation history and session working state.

Kept strictly in-memory for the active session and completely separate from
permanent SQLite long-term memory (MemoryStore).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from memory.privacy import redact_memory_secrets

DEFAULT_MAX_TURNS = 10
DEFAULT_MAX_CONTEXT_CHARS = 8_000
DEFAULT_MAX_PERSISTED_MESSAGES = 200
DEFAULT_MAX_WORKING_NOTES = 20


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def extract_entry_text(entry: Any) -> str:
    """Safely extract text content from a Gemini-style or role/content history entry."""
    if not isinstance(entry, dict):
        return ""
    parts = entry.get("parts")
    if isinstance(parts, list):
        if parts and isinstance(parts[0], dict):
            text = parts[0].get("text", "")
            return text if isinstance(text, str) else ""
        return ""
    content = entry.get("content")
    return content if isinstance(content, str) else ""


def sanitize_history_entry(entry: Any) -> dict[str, Any] | None:
    """Return a secret-redacted copy of a valid history entry, or None if malformed."""
    if not isinstance(entry, dict):
        return None
    raw_role = entry.get("role", "user")
    role = raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else "user"
    text = extract_entry_text(entry)
    redacted = redact_memory_secrets(text)
    if "parts" in entry:
        return {"role": role, "parts": [{"text": redacted}]}
    return {"role": role, "content": redacted}


def sanitize_history(history: Any) -> list[dict[str, Any]]:
    """Filter malformed entries and redact secrets from a history list."""
    if not isinstance(history, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for entry in history:
        normalized = sanitize_history_entry(entry)
        if normalized is not None:
            cleaned.append(normalized)
    return cleaned


def bound_persisted_history(
    history: list[dict[str, Any]],
    *,
    max_messages: int = DEFAULT_MAX_PERSISTED_MESSAGES,
) -> list[dict[str, Any]]:
    """Return a secret-redacted slice of history bounded to at most max_messages entries."""
    _validate_positive_int(max_messages, "max_messages")
    cleaned = sanitize_history(history)
    if len(cleaned) <= max_messages:
        return cleaned
    return cleaned[-max_messages:]


def build_bounded_messages(
    history: list[Any],
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> list[dict[str, str]]:
    """Convert history into a bounded sliding window of role/content messages for the LLM.

    Walks newest-to-oldest so the most recent messages are always prioritized,
    enforcing both max_turns (2 * max_turns messages) and max_chars total content.
    """
    _validate_positive_int(max_turns, "max_turns")
    _validate_positive_int(max_chars, "max_chars")

    if not isinstance(history, list) or not history:
        return []

    max_messages = max_turns * 2
    selected: list[dict[str, str]] = []
    used_chars = 0

    for raw_entry in reversed(history):
        if len(selected) >= max_messages:
            break
        if not isinstance(raw_entry, dict):
            continue
        raw_role = raw_entry.get("role", "user")
        role = raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else "user"
        text = redact_memory_secrets(extract_entry_text(raw_entry))

        if not selected and len(text) > max_chars:
            # Always keep at least the latest message, clipped to max_chars.
            text = text[-max_chars:]
            selected.append({"role": role, "content": text})
            used_chars += len(text)
            break

        if used_chars + len(text) > max_chars:
            break

        selected.append({"role": role, "content": text})
        used_chars += len(text)

    selected.reverse()
    return selected


@dataclass
class SessionWorkingState:
    """Lightweight ephemeral working state for the active chat session."""

    active_goal: str | None = None
    last_plan_goal: str | None = None
    last_execution_status: str | None = None
    notes: list[str] = field(default_factory=list)
    max_notes: int = DEFAULT_MAX_WORKING_NOTES

    def add_note(self, note: str) -> None:
        if not isinstance(note, str) or not note.strip():
            return
        cleaned = redact_memory_secrets(note.strip())
        self.notes.append(cleaned)
        if len(self.notes) > self.max_notes:
            self.notes = self.notes[-self.max_notes :]

    def clear(self) -> None:
        self.active_goal = None
        self.last_plan_goal = None
        self.last_execution_status = None
        self.notes.clear()


class ShortTermMemory:
    """Manages bounded active conversation context and ephemeral session working state."""

    def __init__(
        self,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_persisted_messages: int = DEFAULT_MAX_PERSISTED_MESSAGES,
    ) -> None:
        self.max_turns = _validate_positive_int(max_turns, "max_turns")
        self.max_chars = _validate_positive_int(max_chars, "max_chars")
        self.max_persisted_messages = _validate_positive_int(
            max_persisted_messages, "max_persisted_messages"
        )
        self.working_state = SessionWorkingState()

    def build_context_messages(
        self,
        history: list[Any],
        pending_user_message: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        """Return bounded role/content messages for the LLM from history (+ pending turn)."""
        combined = list(history) if isinstance(history, list) else []
        if pending_user_message is not None:
            combined.append(pending_user_message)
        return build_bounded_messages(
            combined,
            max_turns=self.max_turns,
            max_chars=self.max_chars,
        )

    def prepare_for_persistence(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Redact secrets and bound persisted history without mutating caller input."""
        return bound_persisted_history(
            history,
            max_messages=self.max_persisted_messages,
        )
