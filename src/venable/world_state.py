"""Central, thread-safe world state.

The agent's picture of the machine lives here: the active window, the focused
UI element, the latest screen text / accessibility snapshot, and a bounded ring
of recent observations. Perception writes to it; the planner and agent read
from it.

Design:
  * All mutation and reads go through a single re-entrant lock, so perception
    running on one thread and planning on another never tear a read.
  * Readers get an immutable ``WorldSnapshot`` (a frozen dataclass with copied
    collections) rather than live internal references, so holding a snapshot
    can never be corrupted by a concurrent update and callers don't need to
    hold the lock.
  * Every mutation bumps a monotonic ``revision`` and refreshes ``updated_at``,
    which lets planners cheaply detect "has the world changed since I last
    looked?".
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Protocol, Sequence

from .types import Observation

# Keys in an Observation's ``data`` that describe the world and are merged into
# the store by ``ingest_observation``.
PERCEPTION_KEYS = ("active_window", "focused_element", "screen_text", "accessibility")

_UNSET = object()


@dataclass(frozen=True)
class WindowInfo:
    title: str = ""
    app: str = ""
    bounds: Optional[tuple] = None  # (x, y, width, height)


@dataclass(frozen=True)
class ElementInfo:
    role: str = ""
    name: str = ""
    value: str = ""


@dataclass(frozen=True)
class WorldSnapshot:
    """An immutable point-in-time view of the world."""

    revision: int
    updated_at: float
    active_window: Optional[WindowInfo]
    focused_element: Optional[ElementInfo]
    screen_text: str
    accessibility: tuple
    recent_observations: tuple  # oldest -> newest

    @property
    def last_observation(self) -> Optional[Observation]:
        return self.recent_observations[-1] if self.recent_observations else None

    def text_contains(self, needle: str) -> bool:
        return needle.lower() in self.screen_text.lower()


class WorldStateReader(Protocol):
    """Something that can be handed the world state to read from.

    Planners that want live perception implement ``bind_world_state``; the agent
    calls it before running. Planners that don't simply omit the method.
    """

    def bind_world_state(self, world: "WorldState") -> None: ...


def _to_window(value: Any) -> Optional[WindowInfo]:
    if value is None or isinstance(value, WindowInfo):
        return value
    if isinstance(value, str):
        return WindowInfo(title=value)
    if isinstance(value, Mapping):
        return WindowInfo(
            title=str(value.get("title", "")),
            app=str(value.get("app", "")),
            bounds=tuple(value["bounds"]) if value.get("bounds") is not None else None,
        )
    raise TypeError(f"cannot interpret {value!r} as a window")


def _to_element(value: Any) -> Optional[ElementInfo]:
    if value is None or isinstance(value, ElementInfo):
        return value
    if isinstance(value, str):
        return ElementInfo(name=value)
    if isinstance(value, Mapping):
        return ElementInfo(
            role=str(value.get("role", "")),
            name=str(value.get("name", "")),
            value=str(value.get("value", "")),
        )
    raise TypeError(f"cannot interpret {value!r} as an element")


class WorldState:
    def __init__(self, max_observations: int = 50) -> None:
        self._lock = threading.RLock()
        self._active_window: Optional[WindowInfo] = None
        self._focused_element: Optional[ElementInfo] = None
        self._screen_text: str = ""
        self._accessibility: List[dict] = []
        self._observations: Deque[Observation] = deque(maxlen=max_observations)
        self._revision = 0
        self._updated_at = time.time()
        self._listeners: List[Callable[[WorldSnapshot], None]] = []

    # -- mutation -----------------------------------------------------------
    def update(
        self,
        *,
        active_window: Any = _UNSET,
        focused_element: Any = _UNSET,
        screen_text: Any = _UNSET,
        accessibility: Any = _UNSET,
    ) -> WorldSnapshot:
        """Update only the fields provided. Returns the new snapshot."""
        with self._lock:
            if active_window is not _UNSET:
                self._active_window = _to_window(active_window)
            if focused_element is not _UNSET:
                self._focused_element = _to_element(focused_element)
            if screen_text is not _UNSET:
                self._screen_text = str(screen_text)
            if accessibility is not _UNSET:
                self._accessibility = [dict(e) for e in (accessibility or [])]
            snap = self._bump_and_snapshot_locked()
        self._notify(snap)
        return snap

    def record_observation(self, obs: Observation) -> WorldSnapshot:
        with self._lock:
            self._observations.append(obs)
            snap = self._bump_and_snapshot_locked()
        self._notify(snap)
        return snap

    def ingest_observation(self, obs: Observation) -> WorldSnapshot:
        """Record an observation and merge any perception keys from its data.

        This is the single entry point the agent uses per step: it keeps the
        recent-observation ring current and folds perception (window, focused
        element, screen text, accessibility) into the store when a tool reports
        it.
        """
        data = obs.data or {}
        kwargs = {k: data[k] for k in PERCEPTION_KEYS if k in data}
        with self._lock:
            self._observations.append(obs)
            if "active_window" in kwargs:
                self._active_window = _to_window(kwargs["active_window"])
            if "focused_element" in kwargs:
                self._focused_element = _to_element(kwargs["focused_element"])
            if "screen_text" in kwargs:
                self._screen_text = str(kwargs["screen_text"])
            if "accessibility" in kwargs:
                self._accessibility = [dict(e) for e in (kwargs["accessibility"] or [])]
            snap = self._bump_and_snapshot_locked()
        self._notify(snap)
        return snap

    def clear(self) -> WorldSnapshot:
        with self._lock:
            self._active_window = None
            self._focused_element = None
            self._screen_text = ""
            self._accessibility = []
            self._observations.clear()
            snap = self._bump_and_snapshot_locked()
        self._notify(snap)
        return snap

    # -- reads --------------------------------------------------------------
    def snapshot(self) -> WorldSnapshot:
        with self._lock:
            return self._snapshot_locked()

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def active_window(self) -> Optional[WindowInfo]:
        with self._lock:
            return self._active_window

    def focused_element(self) -> Optional[ElementInfo]:
        with self._lock:
            return self._focused_element

    def screen_text(self) -> str:
        with self._lock:
            return self._screen_text

    def last_observation(self) -> Optional[Observation]:
        with self._lock:
            return self._observations[-1] if self._observations else None

    def recent_observations(self, n: Optional[int] = None) -> tuple:
        with self._lock:
            obs = list(self._observations)
        return tuple(obs if n is None else obs[-n:])

    def text_contains(self, needle: str) -> bool:
        with self._lock:
            return needle.lower() in self._screen_text.lower()

    # -- listeners ----------------------------------------------------------
    def subscribe(self, listener: Callable[[WorldSnapshot], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    # -- internals ----------------------------------------------------------
    def _bump_and_snapshot_locked(self) -> WorldSnapshot:
        self._revision += 1
        self._updated_at = time.time()
        return self._snapshot_locked()

    def _snapshot_locked(self) -> WorldSnapshot:
        return WorldSnapshot(
            revision=self._revision,
            updated_at=self._updated_at,
            active_window=self._active_window,
            focused_element=self._focused_element,
            screen_text=self._screen_text,
            accessibility=tuple(dict(e) for e in self._accessibility),
            recent_observations=tuple(self._observations),
        )

    def _notify(self, snap: WorldSnapshot) -> None:
        # Listeners are invoked outside the lock with an immutable snapshot.
        for listener in list(self._listeners):
            try:
                listener(snap)
            except Exception:  # noqa: BLE001 - a bad listener must not break perception
                pass
