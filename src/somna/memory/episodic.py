"""SQLite-backed Episodic Memory Store (Hippocampus / Daytime short-term memory)."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from somna.core.types import EpisodicRecord, MemoryStatus


class EpisodicMemoryStore:
    """Fast, editable daytime memory store with contradiction deprecation."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodic_memory (
                record_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                domain TEXT NOT NULL,
                user_input TEXT NOT NULL,
                agent_response TEXT NOT NULL,
                fact_key TEXT,
                fact_value TEXT,
                confidence REAL NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_episodic_domain_status "
            "ON episodic_memory (domain, status)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_episodic_fact_key "
            "ON episodic_memory (fact_key)"
        )
        self._conn.commit()

    def add(self, record: EpisodicRecord) -> EpisodicRecord:
        """Insert a daytime interaction; deprecate older conflicting facts if fact_key matches."""
        if record.fact_key and record.status == MemoryStatus.ACTIVE:
            self._conn.execute(
                """
                UPDATE episodic_memory
                SET status = ?
                WHERE fact_key = ?
                  AND status IN (?, ?)
                  AND (fact_value IS NULL OR fact_value != ?)
                """,
                (
                    MemoryStatus.DEPRECATED.value,
                    record.fact_key,
                    MemoryStatus.ACTIVE.value,
                    MemoryStatus.CONSOLIDATED.value,
                    record.fact_value or "",
                ),
            )

        self._conn.execute(
            """
            INSERT INTO episodic_memory (
                record_id, created_at, domain, user_input, agent_response,
                fact_key, fact_value, confidence, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.record_id,
                record.created_at.isoformat(),
                record.domain,
                record.user_input,
                record.agent_response,
                record.fact_key,
                record.fact_value,
                record.confidence,
                record.status.value,
            ),
        )
        self._conn.commit()
        return record

    def search(
        self,
        query: str,
        domain: str | None = None,
        limit: int = 5,
    ) -> list[EpisodicRecord]:
        """Keyword/recency retrieval (upgraded to vector similarity in Phase 2)."""
        tokens = [t.strip().lower() for t in query.split() if len(t.strip()) >= 3]
        sql = "SELECT * FROM episodic_memory WHERE status IN (?, ?)"
        params: list[object] = [MemoryStatus.ACTIVE.value, MemoryStatus.CONSOLIDATED.value]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY created_at DESC LIMIT 100"

        rows = self._conn.execute(sql, params).fetchall()
        records = [self._row_to_record(r) for r in rows]
        if not tokens:
            return records[:limit]

        scored: list[tuple[int, EpisodicRecord]] = []
        for rec in records:
            haystack = (
                f"{rec.user_input} {rec.agent_response} "
                f"{rec.fact_key or ''} {rec.fact_value or ''}"
            ).lower()
            score = sum(1 for tok in tokens if tok in haystack)
            if score > 0:
                scored.append((score, rec))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [rec for _, rec in scored[:limit]]

    def list_by_status(
        self,
        status: MemoryStatus,
        domain: str | None = None,
    ) -> list[EpisodicRecord]:
        sql = "SELECT * FROM episodic_memory WHERE status = ?"
        params: list[object] = [status.value]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY created_at ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def update_status(self, record_id: str, status: MemoryStatus) -> None:
        self._conn.execute(
            "UPDATE episodic_memory SET status = ? WHERE record_id = ?",
            (status.value, record_id),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> EpisodicRecord:
        return EpisodicRecord(
            record_id=row["record_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            domain=row["domain"],
            user_input=row["user_input"],
            agent_response=row["agent_response"],
            fact_key=row["fact_key"],
            fact_value=row["fact_value"],
            confidence=float(row["confidence"]),
            status=MemoryStatus(row["status"]),
        )
