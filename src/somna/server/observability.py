"""Structured JSONL observability logger for veto events, 2PC receipts, and sleep cycles."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from somna.core.types import utc_now


class JsonAuditLogger:
    """Thread-safe append-only JSONL audit log for Somna Dev Server observability."""

    def __init__(self, log_path: str | Path) -> None:
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def log(self, event_type: str, payload: dict[str, Any]) -> None:
        entry = {
            "timestamp": utc_now().isoformat(),
            "event_type": event_type,
            **payload,
        }
        line = json.dumps(entry, default=str) + "\n"
        with self._lock:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def read_events(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        with self._lock:
            return [
                json.loads(line)
                for line in self._path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
