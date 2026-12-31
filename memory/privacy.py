"""Privacy guard for memory redaction, sensitive-content rejection, consent, and provenance.

Responsibilities are kept strictly separated:
1. Secret redaction (`redact_memory_secrets`) — masks known secret/token patterns.
2. Sensitive-content rejection (`detect_sensitive_content` / `reject_sensitive_content`) —
   blocks raw `.env` dumps, private key blocks, and credential JSON blobs from storage.
   Note: This is pattern-based defense-in-depth, NOT comprehensive PII detection.
3. Consent eligibility (`check_storage_eligibility`) — enforces `auto_capture_permanent=False`
   by default so unsolicited or ephemeral content is never persisted permanently.
4. Provenance classification (`validate_provenance`) — preserves origin trust level
   without silently upgrading untrusted or system-derived data.
"""

from __future__ import annotations

import json
import re
from typing import Any

from execution.safety import redact_secrets
from memory.types import (
    ConsentStatus,
    MemoryPolicy,
    MemoryPrivacyError,
    MemoryProvenance,
    MemoryRecord,
)

_ENV_LINE_RE = re.compile(
    r"(?im)^\s*(?:export\s+)?[A-Z][A-Z0-9_]{2,}\s*=\s*\S+"
)
_SENSITIVE_ENV_KEY_RE = re.compile(
    r"(?im)^\s*(?:export\s+)?[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PRIVATE_KEY|CREDENTIALS?|DATABASE_URL)[A-Z0-9_]*\s*=\s*\S+"
)
_PRIVATE_KEY_HEADER_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE,
)
_CREDENTIAL_JSON_KEYS = frozenset(
    {
        "private_key",
        "private_key_id",
        "client_secret",
        "refresh_token",
        "access_token",
        "aws_secret_access_key",
    }
)


def redact_memory_secrets(text: str) -> str:
    """Redact known API key, token, and secret-assignment patterns from memory text."""
    if not isinstance(text, str):
        raise ValueError("Memory text must be a string.")
    return redact_secrets(text)


def detect_sensitive_content(text: str) -> str | None:
    """Return a rejection reason if text looks like a raw secret dump, else None.

    Does NOT claim comprehensive PII detection (e.g. arbitrary names or addresses).
    Targets raw private keys, `.env`-style secret blocks, and credential JSON blobs.
    """
    if not isinstance(text, str) or not text.strip():
        return "Memory content cannot be empty."

    if _PRIVATE_KEY_HEADER_RE.search(text):
        return "Refusing to store private key material in memory."

    if _SENSITIVE_ENV_KEY_RE.search(text):
        return "Refusing to store .env-style secret assignment in memory."

    env_lines = _ENV_LINE_RE.findall(text)
    if len(env_lines) >= 3:
        return "Refusing to store multi-line .env configuration dump in memory."

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            lowered_keys = {str(k).strip().lower() for k in parsed}
            if lowered_keys & _CREDENTIAL_JSON_KEYS:
                return "Refusing to store credential JSON payload in memory."

    return None


def reject_sensitive_content(text: str) -> None:
    """Raise MemoryPrivacyError if text contains rejectable sensitive material."""
    reason = detect_sensitive_content(text)
    if reason is not None:
        raise MemoryPrivacyError(reason)


def validate_provenance(
    provenance: MemoryProvenance,
    policy: MemoryPolicy,
) -> MemoryProvenance:
    """Validate provenance rules without ever upgrading untrusted provenance."""
    if not isinstance(provenance, MemoryProvenance):
        raise MemoryPrivacyError(f"Invalid memory provenance: {provenance!r}.")
    if provenance is MemoryProvenance.UNTRUSTED_IMPORT and not policy.allow_untrusted_permanent:
        raise MemoryPrivacyError(
            "Permanent storage of UNTRUSTED_IMPORT memory is disallowed by policy."
        )
    return provenance


def check_storage_eligibility(
    record: MemoryRecord,
    policy: MemoryPolicy,
) -> None:
    """Verify consent and provenance eligibility before persisting a MemoryRecord."""
    if not isinstance(record, MemoryRecord):
        raise MemoryPrivacyError("Expected a MemoryRecord instance.")
    if not isinstance(policy, MemoryPolicy):
        raise MemoryPrivacyError("Expected a MemoryPolicy instance.")

    if record.consent is ConsentStatus.DENIED:
        raise MemoryPrivacyError("Memory storage denied by consent status (DENIED).")

    if record.consent is ConsentStatus.EPHEMERAL_ONLY:
        raise MemoryPrivacyError(
            "EPHEMERAL_ONLY memory cannot be written to permanent storage."
        )

    if record.consent is ConsentStatus.OPT_IN and not policy.auto_capture_permanent:
        raise MemoryPrivacyError(
            "Automatic permanent memory capture is disabled by default; "
            "explicit user consent is required."
        )

    validate_provenance(record.provenance, policy)


def prepare_record_for_storage(
    record: MemoryRecord,
    policy: MemoryPolicy | None = None,
) -> MemoryRecord:
    """Run all privacy stages in order and return a sanitized copy ready for MemoryStore.

    Stages:
    1. Reject raw sensitive content (.env dumps, private keys, credential JSON).
    2. Check consent and provenance eligibility against MemoryPolicy.
    3. Redact any remaining secret patterns and enforce max_content_chars.
    4. Redact metadata string values without altering provenance or consent.
    """
    active_policy = policy if policy is not None else MemoryPolicy()

    reject_sensitive_content(record.content)
    check_storage_eligibility(record, active_policy)

    redacted_content = redact_memory_secrets(record.content).strip()
    if not redacted_content:
        raise MemoryPrivacyError("Memory content is empty after secret redaction.")
    if len(redacted_content) > active_policy.max_content_chars:
        raise MemoryPrivacyError(
            f"Memory content length ({len(redacted_content)} chars) exceeds policy limit "
            f"({active_policy.max_content_chars} chars)."
        )

    sanitized_metadata: dict[str, Any] = {}
    for key, value in record.metadata.items():
        if isinstance(value, str):
            sanitized_metadata[key] = redact_memory_secrets(value)
        else:
            sanitized_metadata[key] = value

    return MemoryRecord(
        record_id=record.record_id,
        content=redacted_content,
        category=record.category,
        provenance=record.provenance,
        consent=record.consent,
        tags=record.tags,
        metadata=sanitized_metadata,
        importance=record.importance,
        created_at=record.created_at,
        updated_at=record.updated_at,
        expires_at=record.expires_at,
    )
