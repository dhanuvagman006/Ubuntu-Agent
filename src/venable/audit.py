"""Persistent audit trail.

An operating agent touches the real machine, so every decision should be
recorded: what was planned, how the safety guard ruled on it, and what happened.
Records are written as JSON Lines (one JSON object per line) so they're easy to
tail, grep, and post-process.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from .safety import Verdict
from .types import Observation, ToolCall


class AuditLog:
    def __init__(self, path: Path, echo: bool = False) -> None:
        self.path = Path(path)
        self.echo = echo
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._count = 0

    def record(
        self,
        step_num: int,
        call: ToolCall,
        verdict: Optional[Verdict],
        observation: Optional[Observation],
    ) -> None:
        entry = {
            "ts": time.time(),
            "step": step_num,
            "tool": call.tool,
            "args": _safe(call.args),
            "reason": call.reason,
        }
        if verdict is not None:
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
        line = json.dumps(entry, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        self._count += 1
        if self.echo:
            print(line)

    @property
    def count(self) -> int:
        return self._count

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if raw:
                out.append(json.loads(raw))
        return out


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
