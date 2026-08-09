"""Filesystem tools, all confined to the configured workspace."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..types import Observation
from .base import Tool


class _WorkspaceTool(Tool):
    def _resolve(self, path: str) -> Path:
        p = (self.config.workspace / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
        if not self.config.contains(p):
            raise PermissionError(f"{p} is outside workspace {self.config.workspace}")
        return p


class ReadFileTool(_WorkspaceTool):
    name = "read_file"
    description = "Read a UTF-8 text file from the workspace."

    def run(self, path: str = "", **_: Any) -> Observation:
        p = self._resolve(path)
        if not p.exists():
            return Observation(tool=self.name, ok=False, error=f"no such file: {path}")
        text = p.read_text(encoding="utf-8", errors="replace")
        return Observation(tool=self.name, ok=True, output=text, data={"bytes": len(text)})


class WriteFileTool(_WorkspaceTool):
    name = "write_file"
    description = "Write text to a file in the workspace, creating parents as needed."

    def run(self, path: str = "", content: str = "", **_: Any) -> Observation:
        p = self._resolve(path)
        if self.config.dry_run:
            return Observation(tool=self.name, ok=True, output=f"[dry-run] would write {len(content)} bytes to {path}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return Observation(tool=self.name, ok=True, output=f"wrote {len(content)} bytes to {path}", data={"bytes": len(content)})


class ListDirTool(_WorkspaceTool):
    name = "list_dir"
    description = "List entries of a directory in the workspace."

    def run(self, path: str = ".", **_: Any) -> Observation:
        p = self._resolve(path)
        if not p.exists():
            return Observation(tool=self.name, ok=False, error=f"no such directory: {path}")
        if not p.is_dir():
            return Observation(tool=self.name, ok=False, error=f"not a directory: {path}")
        entries = sorted(e.name + ("/" if e.is_dir() else "") for e in p.iterdir())
        return Observation(tool=self.name, ok=True, output="\n".join(entries), data={"count": len(entries)})


class DeleteFileTool(_WorkspaceTool):
    name = "delete_file"
    description = "Delete a file in the workspace."

    def run(self, path: str = "", **_: Any) -> Observation:
        p = self._resolve(path)
        if not p.exists():
            return Observation(tool=self.name, ok=False, error=f"no such file: {path}")
        if self.config.dry_run:
            return Observation(tool=self.name, ok=True, output=f"[dry-run] would delete {path}")
        p.unlink()
        return Observation(tool=self.name, ok=True, output=f"deleted {path}")
