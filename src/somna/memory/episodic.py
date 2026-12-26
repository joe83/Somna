"""SQLite-backed Episodic Memory Store (Hippocampus / Daytime short-term memory)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from somna.core.types import EpisodicRecord, MemoryStatus
from somna.memory.embeddings import (
    EmbeddingProvider,
    HashEmbeddingProvider,
    cosine_similarity,
)


class EpisodicMemoryStore:
    """Fast, editable daytime memory store with semantic vector retrieval & contradiction deprecation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._embedder = embedder or HashEmbeddingProvider()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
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
                status TEXT NOT NULL,
                embedding TEXT
            )
            """
        )
        # Auto-migrate existing Phase 0/1 databases that lack the embedding column.
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(episodic_memory)").fetchall()
        }
        if "embedding" not in cols:
            self._conn.execute("ALTER TABLE episodic_memory ADD COLUMN embedding TEXT")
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

        embed_text = (
            f"{record.user_input} {record.fact_key or ''} {record.fact_value or ''}".strip()
        )
        vector_json = json.dumps(self._embedder.embed(embed_text))

        self._conn.execute(
            """
            INSERT INTO episodic_memory (
                record_id, created_at, domain, user_input, agent_response,
                fact_key, fact_value, confidence, status, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                vector_json,
            ),
        )
        self._conn.commit()
        return record

    def search(
        self,
        query: str,
        domain: str | None = None,
        limit: int = 5,
        min_score: float = 0.05,
    ) -> list[EpisodicRecord]:
        """Hybrid semantic cosine-similarity + keyword retrieval over active/consolidated memory."""
        sql = "SELECT * FROM episodic_memory WHERE status IN (?, ?)"
        params: list[object] = [MemoryStatus.ACTIVE.value, MemoryStatus.CONSOLIDATED.value]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY created_at DESC LIMIT 200"

        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        query_vec = self._embedder.embed(query)
        tokens = [t.strip().lower() for t in query.split() if len(t.strip()) >= 3]

        scored: list[tuple[float, EpisodicRecord]] = []
        for row in rows:
            rec = self._row_to_record(row)
            emb_raw = row["embedding"]
            if emb_raw:
                rec_vec = json.loads(emb_raw)
            else:
                rec_vec = self._embedder.embed(
                    f"{rec.user_input} {rec.fact_key or ''} {rec.fact_value or ''}"
                )
            sem_score = max(0.0, cosine_similarity(query_vec, rec_vec))

            haystack = (
                f"{rec.user_input} {rec.agent_response} "
                f"{rec.fact_key or ''} {rec.fact_value or ''}"
            ).lower()
            kw_hits = sum(1 for tok in tokens if tok in haystack)
            kw_score = (kw_hits / len(tokens)) if tokens else 0.0

            combined = 0.70 * sem_score + 0.30 * kw_score
            if combined >= min_score:
                scored.append((combined, rec))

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
