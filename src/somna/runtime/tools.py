"""Sandboxed Tool Registry with strict workspace-jail path-traversal protection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from somna.core.exceptions import TwoPhaseCommitError
from somna.runtime.two_phase_commit import TwoPhaseCommitBroker


class SandboxedToolRegistry:
    """Provides workspace-jailed note/file tools wired strictly through TwoPhaseCommitBroker."""

    def __init__(self, sandbox_root: str | Path) -> None:
        self._root = Path(sandbox_root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def _safe_path(self, relative_name: str) -> Path:
        """Resolve a user-supplied filename inside sandbox_root; block path traversal."""
        if not relative_name or "\x00" in relative_name:
            raise TwoPhaseCommitError("Invalid note path.")
        candidate = (self._root / relative_name).resolve()
        try:
            candidate.relative_to(self._root)
        except ValueError as exc:
            raise TwoPhaseCommitError(
                f"Path traversal blocked: '{relative_name}' escapes sandbox '{self._root}'."
            ) from exc
        return candidate

    def read_note(self, args: dict[str, Any]) -> str:
        path = self._safe_path(str(args.get("filename", "")))
        if not path.exists():
            raise TwoPhaseCommitError(f"Note not found: {path.name}")
        return path.read_text(encoding="utf-8")

    def write_note(self, args: dict[str, Any]) -> str:
        filename = str(args.get("filename") or f"{args.get('title', 'untitled')}.md")
        content = str(args.get("content", ""))
        path = self._safe_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Saved note '{path.name}' ({len(content)} bytes)"

    def list_notes(self, _args: dict[str, Any]) -> list[str]:
        return sorted(
            str(p.relative_to(self._root)).replace("\\", "/")
            for p in self._root.rglob("*")
            if p.is_file()
        )

    def delete_note(self, args: dict[str, Any]) -> str:
        path = self._safe_path(str(args.get("filename", "")))
        if not path.exists():
            raise TwoPhaseCommitError(f"Note not found: {path.name}")
        path.unlink()
        return f"Deleted note '{path.name}'"

    def register_into(self, broker: TwoPhaseCommitBroker) -> None:
        """Register all sandboxed tools into the provided TwoPhaseCommitBroker."""
        broker.register_tool("read_note", self.read_note)
        broker.register_tool("write_note", self.write_note)
        broker.register_tool("list_notes", self.list_notes)
        broker.register_tool("delete_note", self.delete_note)
