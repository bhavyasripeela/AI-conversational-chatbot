"""Offline unit tests for memory.store (SQLite + FTS5 CRUD, search, expiry)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from memory import (
    ConsentStatus,
    MemoryCategory,
    MemoryPolicy,
    MemoryProvenance,
    MemoryRecord,
    MemoryStore,
    MemoryUnsupportedError,
    check_fts5_support,
)


class TestMemoryStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.store = MemoryStore(workspace_root=self.root)
        self.addCleanup(self.store.close)

    def test_fts5_runtime_support_and_clear_failure_when_missing(self) -> None:
        self.assertTrue(check_fts5_support())
        with patch("memory.store.check_fts5_support", return_value=False):
            with self.assertRaises(MemoryUnsupportedError):
                MemoryStore(workspace_root=self.root)

    def test_crud_roundtrip_and_fts_sync(self) -> None:
        rec = self.store.add(
            MemoryRecord(
                content="User prefers concise Python examples with type hints.",
                category=MemoryCategory.PREFERENCE,
                provenance=MemoryProvenance.USER_EXPLICIT,
                consent=ConsentStatus.EXPLICIT,
                tags=("python", "style"),
                metadata={"source": "chat"},
                importance=0.9,
            )
        )
        self.assertIsNotNone(rec.record_id)
        self.assertEqual(rec.tags, ("python", "style"))

        fetched = self.store.get(rec.record_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.content, rec.content)
        self.assertEqual(fetched.category, MemoryCategory.PREFERENCE)
        self.assertEqual(fetched.provenance, MemoryProvenance.USER_EXPLICIT)

        # FTS5 search finds inserted record
        hits = self.store.search("concise python")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].record.record_id, rec.record_id)

        # Update syncs FTS5 index
        updated = self.store.update(
            rec.record_id,
            content="User prefers Rust examples without macros.",
            tags=["rust"],
        )
        self.assertIsNotNone(updated)
        self.assertEqual(self.store.search("concise python"), [])
        rust_hits = self.store.search("Rust macros")
        self.assertEqual(len(rust_hits), 1)
        self.assertEqual(rust_hits[0].record.record_id, rec.record_id)

        # Delete removes row and FTS5 entry
        self.assertTrue(self.store.delete(rec.record_id))
        self.assertFalse(self.store.delete(rec.record_id))
        self.assertIsNone(self.store.get(rec.record_id))
        self.assertEqual(self.store.search("Rust"), [])

    def test_search_sanitizes_fts_operators_and_punctuation(self) -> None:
        self.store.add(
            MemoryRecord(
                content="Calculator script prints 391 using Python.",
                category=MemoryCategory.PROJECT_FACT,
                provenance=MemoryProvenance.TASK_VERIFIED,
                consent=ConsentStatus.EXPLICIT,
            )
        )
        # Punctuation / FTS operators must not raise OperationalError
        hits = self.store.search('calculator: "391" -bad *OR*')
        self.assertEqual(len(hits), 1)
        self.assertEqual(self.store.search("!!! ---"), [])

    def test_expiry_filtering_and_purge(self) -> None:
        now = datetime.now(timezone.utc)
        past = (now - timedelta(hours=1)).isoformat()
        future = (now + timedelta(hours=1)).isoformat()

        expired = self.store.add(
            MemoryRecord(
                content="Temporary expired note about solar.",
                category=MemoryCategory.SESSION_NOTE,
                provenance=MemoryProvenance.SYSTEM_DERIVED,
                consent=ConsentStatus.EXPLICIT,
                expires_at=past,
            )
        )
        active = self.store.add(
            MemoryRecord(
                content="Active note about solar panels.",
                category=MemoryCategory.PROJECT_FACT,
                provenance=MemoryProvenance.USER_EXPLICIT,
                consent=ConsentStatus.EXPLICIT,
                expires_at=future,
            )
        )

        listed = self.store.list_recent()
        self.assertEqual([r.record_id for r in listed], [active.record_id])
        self.assertEqual(len(self.store.search("solar")), 1)
        self.assertEqual(len(self.store.search("solar", include_expired=True)), 2)

        purged = self.store.purge_expired(now=now)
        self.assertEqual(purged, 1)
        self.assertIsNone(self.store.get(expired.record_id))
        self.assertIsNotNone(self.store.get(active.record_id))

    def test_clear_and_validation(self) -> None:
        self.store.add(MemoryRecord(content="Fact one"))
        self.store.add(MemoryRecord(content="Fact two"))
        removed = self.store.clear()
        self.assertEqual(removed, 2)
        self.assertEqual(self.store.list_recent(), [])

        with self.assertRaises(ValueError):
            self.store.get(0)
        with self.assertRaises(ValueError):
            self.store.delete(-1)
        with self.assertRaises(ValueError):
            MemoryRecord(content="   ")
        with self.assertRaises(ValueError):
            MemoryRecord(content="ok", importance=1.5)
        with self.assertRaises(ValueError):
            MemoryPolicy(max_content_chars=0)


if __name__ == "__main__":
    unittest.main()
