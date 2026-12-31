"""Offline unit tests for memory.privacy (redaction, rejection, consent, provenance)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from memory import (
    ConsentStatus,
    MemoryCategory,
    MemoryPolicy,
    MemoryPrivacyError,
    MemoryProvenance,
    MemoryRecord,
    MemoryStore,
    check_storage_eligibility,
    detect_sensitive_content,
    prepare_record_for_storage,
    redact_memory_secrets,
    reject_sensitive_content,
)


class TestMemoryPrivacy(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_redacts_inline_secrets_without_blocking_normal_text(self) -> None:
        text = "User mentioned Bearer abcdefghijklmnop and key gsk_1234567890abcdef in passing."
        redacted = redact_memory_secrets(text)
        self.assertNotIn("abcdefghijklmnop", redacted)
        self.assertNotIn("gsk_1234567890abcdef", redacted)
        self.assertIn("[REDACTED_TOKEN]", redacted)
        self.assertIn("[REDACTED_KEY]", redacted)

    def test_rejects_env_dumps_private_keys_and_credential_json(self) -> None:
        env_assignment = "GROQ_API_KEY=gsk_super_secret_12345"
        multi_env = "FOO_HOST=localhost\nBAR_PORT=8080\nBAZ_MODE=prod\n"
        pem_key = "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----"
        cred_json = '{"type": "service_account", "private_key": "abc", "client_email": "a@b.c"}'

        for payload in (env_assignment, multi_env, pem_key, cred_json):
            with self.subTest(payload=payload[:30]):
                self.assertIsNotNone(detect_sensitive_content(payload))
                with self.assertRaises(MemoryPrivacyError):
                    reject_sensitive_content(payload)

    def test_default_policy_disables_automatic_permanent_capture(self) -> None:
        default_policy = MemoryPolicy()
        self.assertFalse(default_policy.auto_capture_permanent)

        opt_in_rec = MemoryRecord(
            content="Remember my editor is VS Code.",
            category=MemoryCategory.PREFERENCE,
            provenance=MemoryProvenance.USER_CONFIRMED,
            consent=ConsentStatus.OPT_IN,
        )
        with self.assertRaises(MemoryPrivacyError):
            check_storage_eligibility(opt_in_rec, default_policy)

        ephemeral_rec = MemoryRecord(
            content="Session-only scratch note.",
            consent=ConsentStatus.EPHEMERAL_ONLY,
        )
        with self.assertRaises(MemoryPrivacyError):
            check_storage_eligibility(ephemeral_rec, default_policy)

        denied_rec = MemoryRecord(
            content="Do not save this.",
            consent=ConsentStatus.DENIED,
        )
        with self.assertRaises(MemoryPrivacyError):
            check_storage_eligibility(denied_rec, default_policy)

        # Explicit consent succeeds even with auto_capture_permanent=False
        explicit_rec = MemoryRecord(
            content="Remember my editor is VS Code.",
            consent=ConsentStatus.EXPLICIT,
        )
        check_storage_eligibility(explicit_rec, default_policy)

    def test_untrusted_provenance_cannot_be_persisted_by_default(self) -> None:
        policy = MemoryPolicy()
        untrusted = MemoryRecord(
            content="External webpage claimed X.",
            provenance=MemoryProvenance.UNTRUSTED_IMPORT,
            consent=ConsentStatus.EXPLICIT,
        )
        with self.assertRaises(MemoryPrivacyError):
            prepare_record_for_storage(untrusted, policy)

    def test_store_enforces_privacy_guard_on_add(self) -> None:
        with MemoryStore(workspace_root=self.root) as store:
            with self.assertRaises(MemoryPrivacyError):
                store.add(
                    MemoryRecord(
                        content="GEMINI_API_KEY=AIzaSySecret1234567890",
                        consent=ConsentStatus.EXPLICIT,
                    )
                )
            with self.assertRaises(MemoryPrivacyError):
                store.add(
                    MemoryRecord(
                        content="Auto-captured without explicit consent.",
                        consent=ConsentStatus.OPT_IN,
                    )
                )
            self.assertEqual(store.list_recent(), [])


if __name__ == "__main__":
    unittest.main()
