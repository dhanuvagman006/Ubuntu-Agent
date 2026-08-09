"""Persistent memory for Venable.

Three stores, each with a distinct lifetime, plus a retrieval facade the
planner and agent can query:

* **WorkingMemory** — in-run scratchpad. Reset at the start of every run; a
  place for the planner and tools to stash intermediate state.
* **EpisodicMemory** — a JSONL log of past tasks and their outcomes. Append-only
  on disk (when a path is given), always queryable in memory.
* **PreferenceMemory** — durable, user-controllable key/value preferences backed
  by a JSON file, with set/get/list/delete.

``MemoryStore`` composes the three and exposes ``retrieve(goal)`` which returns
the current preferences plus the most relevant past episodes, so a planner can
condition on "what do I know about this user / have I done this before?".

All stores are thread-safe and file-backing is optional: with no path they work
purely in memory, so tests and default runs never litter the disk.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class WorkingMemory:
    """Ephemeral, per-run scratch storage (dict-like, thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: Dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._data.update(kwargs)

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, _MISSING) is not _MISSING

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._data)

    def items(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


_MISSING = object()


class EpisodicMemory:
    """Append-only record of past tasks and outcomes (JSONL when file-backed)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self.path: Optional[Path] = Path(path) if path is not None else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: List[dict] = []
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if raw:
                self._records.append(json.loads(raw))

    def record(self, entry: dict) -> dict:
        entry = dict(entry)
        entry.setdefault("ts", time.time())
        with self._lock:
            self._records.append(entry)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def record_task(self, goal: str, result: Any) -> dict:
        """Summarize an AgentResult into an episodic entry."""
        tools = [step.call.tool for step in getattr(result, "steps", [])]
        return self.record(
            {
                "goal": goal,
                "success": bool(getattr(result, "success", False)),
                "num_steps": int(getattr(result, "num_steps", len(tools))),
                "message": getattr(result, "message", ""),
                "tools": tools,
            }
        )

    def entries(self) -> List[dict]:
        with self._lock:
            return list(self._records)

    def recent(self, n: int = 5) -> List[dict]:
        with self._lock:
            return list(self._records[-n:])

    def search(self, needle: str) -> List[dict]:
        needle = needle.lower()
        with self._lock:
            return [e for e in self._records if needle in str(e.get("goal", "")).lower()]

    def successes(self) -> List[dict]:
        with self._lock:
            return [e for e in self._records if e.get("success")]

    def failures(self) -> List[dict]:
        with self._lock:
            return [e for e in self._records if not e.get("success")]

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


class PreferenceMemory:
    """Durable, user-controllable key/value preferences (JSON file-backed)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self.path: Optional[Path] = Path(path) if path is not None else None
        self._data: Dict[str, Any] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                try:
                    self._data = json.loads(self.path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    self._data = {}

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._save()

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def list(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def delete(self, key: str) -> bool:
        with self._lock:
            existed = key in self._data
            if existed:
                del self._data[key]
                self._save()
            return existed

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        # Atomic write: temp file then replace.
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class MemoryStore:
    """Composes the three stores and offers a retrieval API."""

    def __init__(
        self,
        episodic_path: Optional[Path] = None,
        preferences_path: Optional[Path] = None,
    ) -> None:
        self.working = WorkingMemory()
        self.episodic = EpisodicMemory(episodic_path)
        self.preferences = PreferenceMemory(preferences_path)

    def new_run(self) -> None:
        """Reset per-run scratch at the start of a run."""
        self.working.clear()

    def retrieve(self, goal: str, k: int = 3) -> dict:
        """Return context relevant to ``goal``: preferences + past episodes.

        Relevance is a simple word-overlap score against past goals, falling
        back to most-recent when nothing overlaps — deterministic and cheap.
        """
        goal_words = {w for w in _tokenize(goal)}
        scored = []
        for ep in self.episodic.entries():
            ep_words = set(_tokenize(str(ep.get("goal", ""))))
            overlap = len(goal_words & ep_words)
            scored.append((overlap, ep))
        # Highest overlap first; ties keep original (chronological) order stable.
        scored.sort(key=lambda t: t[0], reverse=True)
        relevant = [ep for score, ep in scored if score > 0][:k]
        if not relevant:
            relevant = self.episodic.recent(k)
        return {
            "preferences": self.preferences.list(),
            "episodes": relevant,
        }


def _tokenize(text: str) -> List[str]:
    return [w for w in "".join(c.lower() if c.isalnum() else " " for c in text).split() if w]
