"""SQLite + FTS5 persistent long-term memory store (stdlib only)."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memory.privacy import prepare_record_for_storage
from memory.types import (
    ConsentStatus,
    DEFAULT_MEMORY_DB_NAME,
    DEFAULT_MEMORY_DIR_NAME,
    MemoryCategory,
    MemoryPolicy,
    MemoryProvenance,
    MemoryRecord,
    MemorySearchResult,
    MemoryStorageError,
    MemoryUnsupportedError,
    utc_now_iso,
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    provenance TEXT NOT NULL,
    consent TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    tags_text TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    importance REAL NOT NULL DEFAULT 0.5,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
CREATE INDEX IF NOT EXISTS idx_memories_updated_at ON memories(updated_at);
CREATE INDEX IF NOT EXISTS idx_memories_expires_at ON memories(expires_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    tags_text,
    category,
    content='memories',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, tags_text, category)
    VALUES (new.id, new.content, new.tags_text, new.category);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags_text, category)
    VALUES ('delete', old.id, old.content, old.tags_text, old.category);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags_text, category)
    VALUES ('delete', old.id, old.content, old.tags_text, old.category);
    INSERT INTO memories_fts(rowid, content, tags_text, category)
    VALUES (new.id, new.content, new.tags_text, new.category);
END;
"""


def check_fts5_support() -> bool:
    """Verify at runtime that this Python SQLite build supports FTS5."""
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(body);")
        conn.execute("DROP TABLE _fts5_probe;")
        return True
    except sqlite3.Error:
        return False
    finally:
        if conn is not None:
            conn.close()


def require_fts5_support() -> None:
    """Raise MemoryUnsupportedError if SQLite FTS5 is unavailable at runtime."""
    if not check_fts5_support():
        raise MemoryUnsupportedError(
            "SQLite FTS5 is not available in this Python environment. "
            "Persistent memory search requires SQLite compiled with ENABLE_FTS5."
        )


def _sanitize_fts_query(raw_query: str) -> str:
    """Convert an arbitrary user query into a safe FTS5 BM25 OR query."""
    tokens = _FTS_TOKEN_RE.findall(raw_query)
    if not tokens:
        return ""
    deduped: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        lowered = tok.lower()
        if lowered not in seen:
            seen.add(lowered)
            deduped.append(f'"{tok}"')
        if len(deduped) >= 16:
            break
    return " OR ".join(deduped)


def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
    tags = tuple(json.loads(row["tags_json"]))
    metadata = json.loads(row["metadata_json"])
    return MemoryRecord(
        record_id=row["id"],
        category=MemoryCategory(row["category"]),
        content=row["content"],
        provenance=MemoryProvenance(row["provenance"]),
        consent=ConsentStatus(row["consent"]),
        tags=tags,
        metadata=metadata,
        importance=row["importance"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        expires_at=row["expires_at"],
    )


class MemoryStore:
    """Persistent SQLite + FTS5 memory store with privacy-guard enforcement."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        workspace_root: str | Path | None = None,
        policy: MemoryPolicy | None = None,
        enable_wal: bool = True,
    ) -> None:
        require_fts5_support()
        self._policy = policy if policy is not None else MemoryPolicy()

        if db_path is not None:
            self.db_path = Path(db_path).expanduser().resolve()
        elif workspace_root is not None:
            root = Path(workspace_root).expanduser().resolve()
            self.db_path = root / DEFAULT_MEMORY_DIR_NAME / DEFAULT_MEMORY_DB_NAME
        else:
            raise ValueError("Specify either 'db_path' or 'workspace_root' for MemoryStore.")

        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            if enable_wal:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to initialize memory database: {exc}") from exc

    @property
    def policy(self) -> MemoryPolicy:
        """Read-only MemoryPolicy enforced on every store write."""
        return self._policy

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise MemoryStorageError("MemoryStore connection is closed.")
        return self._conn

    def add(self, record: MemoryRecord) -> MemoryRecord:
        """Validate, redact, check consent/provenance, and insert a MemoryRecord."""
        conn = self._require_conn()
        clean = prepare_record_for_storage(record, self._policy)
        tags_text = " ".join(clean.tags)

        try:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO memories (
                        category, content, provenance, consent,
                        tags_json, tags_text, metadata_json,
                        importance, created_at, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean.category.value,
                        clean.content,
                        clean.provenance.value,
                        clean.consent.value,
                        json.dumps(list(clean.tags), ensure_ascii=False),
                        tags_text,
                        json.dumps(clean.metadata, ensure_ascii=False, sort_keys=True),
                        clean.importance,
                        clean.created_at,
                        clean.updated_at,
                        clean.expires_at,
                    ),
                )
                new_id = int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to store memory record: {exc}") from exc

        clean.record_id = new_id
        return clean

    def get(self, record_id: int) -> MemoryRecord | None:
        """Return a single MemoryRecord by ID, or None if not found."""
        if isinstance(record_id, bool) or not isinstance(record_id, int) or record_id <= 0:
            raise ValueError(f"record_id must be a positive integer, got {record_id!r}.")
        conn = self._require_conn()
        try:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (record_id,)).fetchone()
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to fetch memory {record_id}: {exc}") from exc
        return _row_to_record(row) if row is not None else None

    def update(
        self,
        record_id: int,
        *,
        content: str | None = None,
        tags: tuple[str, ...] | list[str] | None = None,
        importance: float | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: str | None = None,
        clear_expiry: bool = False,
    ) -> MemoryRecord | None:
        """Update an existing MemoryRecord after re-running privacy and validation checks."""
        existing = self.get(record_id)
        if existing is None:
            return None

        candidate = MemoryRecord(
            record_id=existing.record_id,
            content=content if content is not None else existing.content,
            category=existing.category,
            provenance=existing.provenance,
            consent=existing.consent,
            tags=tuple(tags) if tags is not None else existing.tags,
            metadata=metadata if metadata is not None else existing.metadata,
            importance=importance if importance is not None else existing.importance,
            created_at=existing.created_at,
            updated_at=utc_now_iso(),
            expires_at=None if clear_expiry else (expires_at if expires_at is not None else existing.expires_at),
        )
        clean = prepare_record_for_storage(candidate, self.policy)
        tags_text = " ".join(clean.tags)
        conn = self._require_conn()

        try:
            with conn:
                conn.execute(
                    """
                    UPDATE memories
                    SET content = ?, tags_json = ?, tags_text = ?,
                        metadata_json = ?, importance = ?, updated_at = ?, expires_at = ?
                    WHERE id = ?
                    """,
                    (
                        clean.content,
                        json.dumps(list(clean.tags), ensure_ascii=False),
                        tags_text,
                        json.dumps(clean.metadata, ensure_ascii=False, sort_keys=True),
                        clean.importance,
                        clean.updated_at,
                        clean.expires_at,
                        record_id,
                    ),
                )
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to update memory {record_id}: {exc}") from exc

        return clean

    def delete(self, record_id: int) -> bool:
        """Delete a memory record by ID. Return True if a row was deleted."""
        if isinstance(record_id, bool) or not isinstance(record_id, int) or record_id <= 0:
            raise ValueError(f"record_id must be a positive integer, got {record_id!r}.")
        conn = self._require_conn()
        try:
            with conn:
                cursor = conn.execute("DELETE FROM memories WHERE id = ?", (record_id,))
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to delete memory {record_id}: {exc}") from exc

    def clear(self) -> int:
        """Delete all stored memory records and return the count removed."""
        conn = self._require_conn()
        try:
            with conn:
                cursor = conn.execute("DELETE FROM memories")
                return cursor.rowcount
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to clear memory store: {exc}") from exc

    def list_recent(
        self,
        *,
        limit: int = 20,
        category: MemoryCategory | None = None,
        include_expired: bool = False,
        now_iso: str | None = None,
    ) -> list[MemoryRecord]:
        """List recent memories ordered newest-first."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}.")
        conn = self._require_conn()
        now_val = now_iso or utc_now_iso()

        clauses: list[str] = []
        params: list[Any] = []
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(now_val)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM memories {where_sql} ORDER BY updated_at DESC, id DESC LIMIT ?"
        params.append(limit)

        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to list memories: {exc}") from exc
        return [_row_to_record(row) for row in rows]

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        category: MemoryCategory | None = None,
        include_expired: bool = False,
        now_iso: str | None = None,
    ) -> list[MemorySearchResult]:
        """Search memories using SQLite FTS5 BM25 ranking."""
        if not isinstance(query, str) or not query.strip():
            return []
        safe_query = _sanitize_fts_query(query)
        if not safe_query:
            return []

        effective_limit = limit if limit is not None else self.policy.max_search_results
        if isinstance(effective_limit, bool) or not isinstance(effective_limit, int) or effective_limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {effective_limit!r}.")

        conn = self._require_conn()
        now_val = now_iso or utc_now_iso()

        clauses = ["memories_fts MATCH ?"]
        params: list[Any] = [safe_query]
        if category is not None:
            clauses.append("m.category = ?")
            params.append(category.value)
        if not include_expired:
            clauses.append("(m.expires_at IS NULL OR m.expires_at > ?)")
            params.append(now_val)

        sql = f"""
            SELECT m.*, bm25(memories_fts) AS bm25_rank
            FROM memories_fts
            JOIN memories AS m ON m.id = memories_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25_rank ASC, m.importance DESC, m.updated_at DESC
            LIMIT ?
        """
        params.append(effective_limit)

        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"FTS5 memory search failed: {exc}") from exc

        return [
            MemorySearchResult(record=_row_to_record(row), rank=float(row["bm25_rank"]))
            for row in rows
        ]

    def purge_expired(self, now: datetime | None = None) -> int:
        """Delete all expired memories and return the number removed."""
        conn = self._require_conn()
        now_iso = (now or datetime.now(timezone.utc)).isoformat()
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (now_iso,),
                )
                return cursor.rowcount
        except sqlite3.Error as exc:
            raise MemoryStorageError(f"Failed to purge expired memories: {exc}") from exc
