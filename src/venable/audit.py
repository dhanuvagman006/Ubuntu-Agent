"""Append-only structured audit trail.

An operating agent touches the real machine, so every action must be recorded:
the ToolCall that was planned, its risk classification, the permission decision
the safety guard made, and the result of execution. Records are structured
JSON, one object per line (JSON Lines), written append-only so the trail can be
tailed, grepped, and post-processed, and can never be rewritten in place.

The log works in two modes:
  * **File mode** — given a path, each record is appended to a ``.jsonl`` file.
  * **In-memory mode** — with no path, records are held in memory only. The
    agent uses this by default so a trail is *always* available (via
    ``agent.audit.entries()``) even when no file was requested.

Every record also stays in memory regardless of mode, so ``entries()`` and
``count`` work the same way in tests and at runtime.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

from .safety import Verdict
from .types import Observation, ToolCall


class AuditLog:
    def __init__(self, path: Optional[Path] = None, echo: bool = False) -> None:
        self.path: Optional[Path] = Path(path) if path is not None else None
        self.echo = echo
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: List[dict] = []

    def record(
        self,
        step_num: int,
        call: ToolCall,
        verdict: Optional[Verdict],
        observation: Optional[Observation],
    ) -> dict:
        """Append one structured record. Returns the entry that was written."""
        entry: dict = {
            "ts": time.time(),
            "step": step_num,
            "tool": call.tool,
            "args": _safe(call.args),
            "reason": call.reason,
        }
        if verdict is not None:
            # Risk classification + the permission decision, made explicit.
            entry["decision"] = "allowed" if verdict.allowed else "denied"
            entry["verdict"] = {
                "allowed": verdict.allowed,
                "risk": verdict.risk.value,
                "reason": verdict.reason,
            }
        if observation is not None:
            entry["observation"] = {
                "ok": observation.ok,
                "output": _truncate(observation.output),
                "error": observation.error,
                "duration_s": round(observation.duration_s, 4),
            }

        self._records.append(entry)
        if self.path is not None:
            line = json.dumps(entry, ensure_ascii=False)
            with self.path.open("a", encoding="utf-8") as fh:  # append-only
                fh.write(line + "\n")
        if self.echo:
            print(json.dumps(entry, ensure_ascii=False))
        return entry

    @property
    def count(self) -> int:
        """Number of records written this session."""
        return len(self._records)

    def entries(self) -> List[dict]:
        """Return all records.

        In file mode the on-disk log is the source of truth (so pre-existing
        files are read back too); in memory mode the in-memory records are
        returned.
        """
        if self.path is not None and self.path.exists():
            out: List[dict] = []
            for raw in self.path.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if raw:
                    out.append(json.loads(raw))
            return out
        return list(self._records)


def _safe(obj: object) -> object:
    """Best-effort JSON-safe conversion of tool args."""
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)


def _truncate(text: str, limit: int = 2000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [+{len(text) - limit} chars]"
