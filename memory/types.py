"""Core typed contracts for the AutoPilot AI Phase 5 memory subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

DEFAULT_MEMORY_DIR_NAME = ".autopilot_memory"
DEFAULT_MEMORY_DB_NAME = "memory.db"
DEFAULT_MAX_CONTENT_CHARS = 2_000
DEFAULT_MAX_SEARCH_RESULTS = 5
DEFAULT_MAX_CONTEXT_CHARS = 1_200
DEFAULT_MAX_TAGS = 16


class MemoryError(Exception):
    """Base error for the AutoPilot AI memory subsystem."""


class MemoryStorageError(MemoryError):
    """Raised when persistent memory storage fails."""


class MemoryPrivacyError(MemoryError):
    """Raised when content violates memory privacy, redaction, or consent rules."""


class MemoryUnsupportedError(MemoryError):
    """Raised when required storage capabilities (such as SQLite FTS5) are unavailable."""


class MemoryCategory(str, Enum):
    """Semantic classification of stored memory records."""

    USER_FACT = "user_fact"
    PREFERENCE = "preference"
    PROJECT_FACT = "project_fact"
    TASK_OUTCOME = "task_outcome"
    SESSION_NOTE = "session_note"


class MemoryProvenance(str, Enum):
    """Origin and trust level of a memory record.

    Provenance is tracked independently of consent and is never silently upgraded.
    """

    USER_EXPLICIT = "user_explicit"
    USER_CONFIRMED = "user_confirmed"
    TASK_VERIFIED = "task_verified"
    SYSTEM_DERIVED = "system_derived"
    UNTRUSTED_IMPORT = "untrusted_import"


class ConsentStatus(str, Enum):
    """Consent state governing whether a memory may be persisted permanently."""

    EXPLICIT = "explicit"
    OPT_IN = "opt_in"
    EPHEMERAL_ONLY = "ephemeral_only"
    DENIED = "denied"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _normalize_tags(tags: Any) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, (str, bytes)) or not isinstance(tags, (list, tuple, set, frozenset)):
        raise ValueError("tags must be a sequence or set of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in tags:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Tag entries must be non-empty strings, got {item!r}.")
        norm = item.strip().lower()
        if norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    if len(cleaned) > DEFAULT_MAX_TAGS:
        raise ValueError(f"At most {DEFAULT_MAX_TAGS} tags are allowed per memory record.")
    return tuple(cleaned)


def _validate_iso_timestamp(value: Any, field_name: str) -> str:
    text = _require_non_empty_str(value, field_name)
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid ISO-8601 timestamp, got {value!r}.") from exc
    return text


@dataclass(frozen=True)
class MemoryPolicy:
    """Policy governing memory capture, consent, retention, and retrieval bounds."""

    auto_capture_permanent: bool = False
    allow_untrusted_permanent: bool = False
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
    max_search_results: int = DEFAULT_MAX_SEARCH_RESULTS
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    default_ttl_seconds: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.auto_capture_permanent, bool):
            raise ValueError("auto_capture_permanent must be a boolean.")
        if not isinstance(self.allow_untrusted_permanent, bool):
            raise ValueError("allow_untrusted_permanent must be a boolean.")
        for name in ("max_content_chars", "max_search_results", "max_context_chars"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}.")
        if self.default_ttl_seconds is not None:
            if (
                isinstance(self.default_ttl_seconds, bool)
                or not isinstance(self.default_ttl_seconds, int)
                or self.default_ttl_seconds <= 0
            ):
                raise ValueError(
                    f"default_ttl_seconds must be a positive integer or None, got {self.default_ttl_seconds!r}."
                )


@dataclass
class MemoryRecord:
    """Validated structured memory record."""

    content: str
    category: MemoryCategory = MemoryCategory.USER_FACT
    provenance: MemoryProvenance = MemoryProvenance.USER_EXPLICIT
    consent: ConsentStatus = ConsentStatus.EXPLICIT
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
    record_id: int | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    expires_at: str | None = None

    def __post_init__(self) -> None:
        self.content = _require_non_empty_str(self.content, "content")

        if isinstance(self.category, str) and not isinstance(self.category, MemoryCategory):
            self.category = MemoryCategory(self.category.strip().lower())
        elif not isinstance(self.category, MemoryCategory):
            raise ValueError(f"category must be a MemoryCategory, got {self.category!r}.")

        if isinstance(self.provenance, str) and not isinstance(self.provenance, MemoryProvenance):
            self.provenance = MemoryProvenance(self.provenance.strip().lower())
        elif not isinstance(self.provenance, MemoryProvenance):
            raise ValueError(f"provenance must be a MemoryProvenance, got {self.provenance!r}.")

        if isinstance(self.consent, str) and not isinstance(self.consent, ConsentStatus):
            self.consent = ConsentStatus(self.consent.strip().lower())
        elif not isinstance(self.consent, ConsentStatus):
            raise ValueError(f"consent must be a ConsentStatus, got {self.consent!r}.")

        self.tags = _normalize_tags(self.tags)

        if not isinstance(self.metadata, dict):
            raise ValueError(f"metadata must be a dictionary, got {type(self.metadata).__name__}.")
        self.metadata = dict(self.metadata)

        if (
            isinstance(self.importance, bool)
            or not isinstance(self.importance, (int, float))
            or not (0.0 <= float(self.importance) <= 1.0)
        ):
            raise ValueError(f"importance must be between 0.0 and 1.0, got {self.importance!r}.")
        self.importance = float(self.importance)

        if self.record_id is not None:
            if isinstance(self.record_id, bool) or not isinstance(self.record_id, int) or self.record_id <= 0:
                raise ValueError(f"record_id must be a positive integer or None, got {self.record_id!r}.")

        self.created_at = _validate_iso_timestamp(self.created_at, "created_at")
        self.updated_at = _validate_iso_timestamp(self.updated_at, "updated_at")
        if self.expires_at is not None:
            self.expires_at = _validate_iso_timestamp(self.expires_at, "expires_at")


@dataclass(frozen=True)
class MemorySearchResult:
    """Search hit returned by MemoryStore.search()."""

    record: MemoryRecord
    rank: float
