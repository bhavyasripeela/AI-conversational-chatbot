"""Consent-aware /memory CLI command handler for AutoPilot AI.

All persistent operations go exclusively through MemoryService / MemoryStore.
Commands never accept arbitrary filesystem paths, never bypass privacy or
consent checks, and never silently delete stored memories.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from memory.privacy import detect_sensitive_content, redact_memory_secrets
from memory.retriever import MemoryService
from memory.types import (
    ConsentStatus,
    DEFAULT_MEMORY_DB_NAME,
    DEFAULT_MEMORY_DIR_NAME,
    MemoryCategory,
    MemoryError,
    MemoryProvenance,
)

DEFAULT_LIST_LIMIT = 10
MAX_LIST_LIMIT = 50
_CONFIRM_VALUES = frozenset({"y", "yes"})


def extract_memory_command(user_input: str) -> str | None:
    """Return the argument text after /memory, '' if bare /memory, or None otherwise."""
    if not isinstance(user_input, str):
        return None
    stripped = user_input.strip()
    match = re.match(r"^/memory(?:\s+(.*))?$", stripped, flags=re.IGNORECASE)
    if not match:
        return None
    return (match.group(1) or "").strip()


@dataclass
class MemoryConsentManager:
    """Tracks explicit session consent state for permanent memory capture.

    Defaults to EPHEMERAL_ONLY so permanent capture is disabled by default.
    """

    status: ConsentStatus = ConsentStatus.EPHEMERAL_ONLY

    def set_status(self, new_status: ConsentStatus) -> None:
        if not isinstance(new_status, ConsentStatus):
            raise ValueError(f"Invalid consent status: {new_status!r}.")
        self.status = new_status

    def deny(self) -> None:
        """Disable future permanent memory capture."""
        self.status = ConsentStatus.DENIED

    def can_prompt_for_permanent(self) -> bool:
        """Return True unless the user has explicitly denied permanent storage."""
        return self.status is not ConsentStatus.DENIED

    def allows_outcome_prompt(self) -> bool:
        """Return True only when the user explicitly opted in to outcome-save prompts."""
        return self.status is ConsentStatus.OPT_IN


def _format_help() -> str:
    return "\n".join(
        [
            "=== AutoPilot AI — Memory Commands ===",
            "/memory help               Show this help message",
            "/memory status             Show storage availability, consent state, and count",
            "/memory list [limit]       List recent permanent memories (default 10, max 50)",
            "/memory search <query>     Search permanent memories",
            "/memory remember <text>    Request storing a memory (requires explicit confirmation)",
            "/memory forget <id>        Delete a memory record by numeric ID",
            "/memory clear              Delete ALL permanent memories (requires confirmation)",
            "/memory consent [mode]     Show or set consent (ephemeral | opt-in | deny)",
            "/memory deny               Disable future permanent memory capture",
        ]
    )


def _prompt_confirm(
    prompt: str,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> bool:
    try:
        answer = input_fn(prompt)
    except (EOFError, KeyboardInterrupt):
        output_fn("Cancelled.")
        return False
    return isinstance(answer, str) and answer.strip().lower() in _CONFIRM_VALUES


def _format_record_summary(record) -> str:
    content = redact_memory_secrets(" ".join(record.content.split()))
    if len(content) > 160:
        content = content[:157].rstrip() + "..."
    tags_text = f" tags={','.join(record.tags)}" if record.tags else ""
    return (
        f"[{record.record_id}] ({record.category.value} | {record.provenance.value}"
        f"{tags_text}) {content}"
    )


def _handle_status(
    memory_service: MemoryService,
    consent_manager: MemoryConsentManager,
    output_fn: Callable[[str], None],
) -> None:
    store = memory_service.store
    available = store is not None
    count_text = "unavailable"
    if store is not None:
        try:
            records = store.list_recent(limit=1000, include_expired=False)
            count_text = str(len(records))
        except MemoryError as exc:
            available = False
            count_text = f"error ({redact_memory_secrets(str(exc))})"

    lines = [
        "=== Memory Status ===",
        f"Storage   : {'available' if available else 'unavailable'} "
        f"({DEFAULT_MEMORY_DIR_NAME}/{DEFAULT_MEMORY_DB_NAME})",
        f"Consent   : {consent_manager.status.value}",
        f"Auto-save : {memory_service.policy.auto_capture_permanent}",
        f"Memories  : {count_text}",
    ]
    output_fn("\n".join(lines))


def _handle_list(
    arg: str,
    memory_service: MemoryService,
    output_fn: Callable[[str], None],
) -> None:
    if memory_service.store is None:
        output_fn("Memory storage is unavailable.")
        return
    limit = DEFAULT_LIST_LIMIT
    if arg:
        try:
            parsed = int(arg)
        except ValueError:
            output_fn("Usage: /memory list [positive-integer-limit]")
            return
        if parsed <= 0:
            output_fn("Limit must be a positive integer.")
            return
        limit = min(parsed, MAX_LIST_LIMIT)

    try:
        records = memory_service.store.list_recent(limit=limit)
    except MemoryError as exc:
        output_fn(f"Memory error: {redact_memory_secrets(str(exc))}")
        return

    if not records:
        output_fn("No permanent memories stored.")
        return

    lines = [f"=== Stored Memories (showing {len(records)}) ==="]
    for record in records:
        lines.append(_format_record_summary(record))
    output_fn("\n".join(lines))


def _handle_search(
    query: str,
    memory_service: MemoryService,
    output_fn: Callable[[str], None],
) -> None:
    if memory_service.store is None or memory_service.retriever is None:
        output_fn("Memory storage is unavailable.")
        return
    if not query:
        output_fn("Usage: /memory search <query>")
        return
    try:
        hits = memory_service.retriever.retrieve(query, limit=DEFAULT_LIST_LIMIT)
    except MemoryError as exc:
        output_fn(f"Memory search error: {redact_memory_secrets(str(exc))}")
        return

    if not hits:
        output_fn("No matching memories found.")
        return

    lines = [f"=== Memory Search Results ({len(hits)}) ==="]
    for hit in hits:
        lines.append(_format_record_summary(hit.record))
    output_fn("\n".join(lines))


def _handle_remember(
    text: str,
    memory_service: MemoryService,
    consent_manager: MemoryConsentManager,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> None:
    if memory_service.store is None:
        output_fn("Memory storage is unavailable.")
        return
    if not text:
        output_fn("Usage: /memory remember <text>")
        return
    if not consent_manager.can_prompt_for_permanent():
        output_fn(
            "Permanent memory storage is currently DENIED. "
            "Run '/memory consent ephemeral' or '/memory consent opt-in' to change consent."
        )
        return

    sensitive_reason = detect_sensitive_content(text)
    if sensitive_reason is not None:
        output_fn(f"Cannot store memory: {sensitive_reason}")
        return

    preview = redact_memory_secrets(" ".join(text.split()))
    if len(preview) > 240:
        preview = preview[:237].rstrip() + "..."
    output_fn(
        "=== Confirm Permanent Memory ===\n"
        f"Category  : {MemoryCategory.USER_FACT.value}\n"
        f"Provenance: {MemoryProvenance.USER_EXPLICIT.value}\n"
        f"Content   : {preview}"
    )
    if not _prompt_confirm("Save this to permanent memory? [y/N]: ", input_fn=input_fn, output_fn=output_fn):
        output_fn("Memory was not saved.")
        return

    try:
        saved = memory_service.remember(
            text,
            category=MemoryCategory.USER_FACT,
            provenance=MemoryProvenance.USER_EXPLICIT,
            consent=ConsentStatus.EXPLICIT,
            importance=0.7,
        )
    except (MemoryError, ValueError) as exc:
        output_fn(f"Memory could not be saved: {redact_memory_secrets(str(exc))}")
        return

    output_fn(f"Saved memory [{saved.record_id}].")


def _handle_forget(
    arg: str,
    memory_service: MemoryService,
    output_fn: Callable[[str], None],
) -> None:
    if memory_service.store is None:
        output_fn("Memory storage is unavailable.")
        return
    if not arg:
        output_fn("Usage: /memory forget <id>")
        return
    try:
        record_id = int(arg)
    except ValueError:
        output_fn("Memory ID must be a positive integer. Usage: /memory forget <id>")
        return
    if record_id <= 0:
        output_fn("Memory ID must be a positive integer.")
        return

    try:
        deleted = memory_service.store.delete(record_id)
    except (MemoryError, ValueError) as exc:
        output_fn(f"Memory error: {redact_memory_secrets(str(exc))}")
        return

    if deleted:
        output_fn(f"Deleted memory [{record_id}].")
    else:
        output_fn(f"Memory [{record_id}] was not found.")


def _handle_clear(
    memory_service: MemoryService,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> None:
    if memory_service.store is None:
        output_fn("Memory storage is unavailable.")
        return
    if not _prompt_confirm(
        "Delete ALL permanent memories? This cannot be undone. [y/N]: ",
        input_fn=input_fn,
        output_fn=output_fn,
    ):
        output_fn("Clear cancelled. No memories were deleted.")
        return

    try:
        removed = memory_service.store.clear()
    except MemoryError as exc:
        output_fn(f"Memory error: {redact_memory_secrets(str(exc))}")
        return

    output_fn(f"Cleared {removed} permanent memory record(s).")


def _handle_consent(
    arg: str,
    consent_manager: MemoryConsentManager,
    output_fn: Callable[[str], None],
) -> None:
    mode = arg.strip().lower()
    if not mode:
        output_fn(
            f"Current memory consent: {consent_manager.status.value}\n"
            "Modes: ephemeral (default, no auto-save), opt-in (prompt to save verified outcomes), deny (block permanent storage)."
        )
        return
    if mode in {"ephemeral", "ephemeral_only", "default"}:
        consent_manager.set_status(ConsentStatus.EPHEMERAL_ONLY)
        output_fn("Memory consent set to ephemeral_only (automatic capture disabled).")
        return
    if mode in {"opt-in", "opt_in", "allow"}:
        consent_manager.set_status(ConsentStatus.OPT_IN)
        output_fn(
            "Memory consent set to opt_in. Eligible verified outcomes will ask for confirmation before saving."
        )
        return
    if mode in {"deny", "off", "disable"}:
        consent_manager.deny()
        output_fn("Memory consent set to denied. Permanent memory storage is disabled.")
        return
    output_fn("Unknown consent mode. Use: ephemeral, opt-in, or deny.")


def handle_memory_command(
    arg_text: str,
    memory_service: MemoryService,
    consent_manager: MemoryConsentManager,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """Dispatch a /memory subcommand safely."""
    stripped = (arg_text or "").strip()
    if not stripped:
        output_fn(_format_help())
        return

    parts = stripped.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in {"help", "?"}:
        output_fn(_format_help())
    elif sub == "status":
        _handle_status(memory_service, consent_manager, output_fn)
    elif sub == "list":
        _handle_list(rest, memory_service, output_fn)
    elif sub == "search":
        _handle_search(rest, memory_service, output_fn)
    elif sub == "remember":
        _handle_remember(rest, memory_service, consent_manager, input_fn=input_fn, output_fn=output_fn)
    elif sub == "forget":
        _handle_forget(rest, memory_service, output_fn)
    elif sub == "clear":
        _handle_clear(memory_service, input_fn=input_fn, output_fn=output_fn)
    elif sub == "consent":
        _handle_consent(rest, consent_manager, output_fn)
    elif sub == "deny":
        consent_manager.deny()
        output_fn("Memory consent set to denied. Permanent memory storage is disabled.")
    else:
        output_fn(f"Unknown /memory subcommand {sub!r}. Type '/memory help' for usage.")
