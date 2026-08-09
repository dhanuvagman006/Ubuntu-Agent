"""Input tools: how the agent physically operates the machine.

Mouse and keyboard control depend on a display server and an optional library
(pyautogui). As with the screenshot tool, we detect backend availability and
degrade gracefully in headless environments instead of crashing. A backend can
be injected for testing.

A backend implements the ``InputBackend`` protocol. All coordinates are absolute
screen pixels.
"""
from __future__ import annotations

import os
import time
from typing import Any, Optional, Protocol, runtime_checkable

from ..config import Config
from ..types import Observation
from .base import Tool


@runtime_checkable
class InputBackend(Protocol):
    def move(self, x: int, y: int) -> None: ...
    def click(self, x: int, y: int, button: str) -> None: ...
    def type_text(self, text: str) -> None: ...
    def press_key(self, key: str) -> None: ...
    def hotkey(self, *keys: str) -> None: ...


def _default_backend() -> Optional[InputBackend]:
    if not os.environ.get("DISPLAY") and os.name != "nt":
        return None  # headless
    try:  # pragma: no cover - requires a display
        import pyautogui  # type: ignore
    except Exception:
        return None

    class _PyAutoGUIBackend:  # pragma: no cover - requires a display
        def move(self, x: int, y: int) -> None:
            pyautogui.moveTo(x, y)

        def click(self, x: int, y: int, button: str) -> None:
            pyautogui.click(x=x, y=y, button=button)

        def type_text(self, text: str) -> None:
            pyautogui.typewrite(text)

        def press_key(self, key: str) -> None:
            pyautogui.press(key)

        def hotkey(self, *keys: str) -> None:
            pyautogui.hotkey(*keys)

    return _PyAutoGUIBackend()


class _InputTool(Tool):
    """Base for input tools; shares one backend and an availability check."""

    def __init__(self, config: Config, backend: Optional[InputBackend] = None) -> None:
        super().__init__(config)
        self._backend = backend if backend is not None else _default_backend()

    @property
    def available(self) -> bool:
        return self._backend is not None

    def _unavailable(self) -> Observation:
        return Observation(
            tool=self.name,
            ok=False,
            error="no input backend available (headless environment)",
            data={"available": False},
        )


class ClickTool(_InputTool):
    name = "click"
    description = "Click the mouse at absolute screen coordinates."

    def run(self, x: int = 0, y: int = 0, button: str = "left", **_: Any) -> Observation:
        if not self.available:
            return self._unavailable()
        if button not in {"left", "right", "middle"}:
            return Observation(tool=self.name, ok=False, error=f"invalid button: {button}")
        if self.config.dry_run:
            return Observation(tool=self.name, ok=True, output=f"[dry-run] would {button}-click at ({x},{y})")
        self._backend.click(int(x), int(y), button)  # type: ignore[union-attr]
        return Observation(tool=self.name, ok=True, output=f"{button}-clicked at ({x},{y})", data={"x": int(x), "y": int(y)})


class MoveMouseTool(_InputTool):
    name = "move_mouse"
    description = "Move the mouse to absolute screen coordinates."

    def run(self, x: int = 0, y: int = 0, **_: Any) -> Observation:
        if not self.available:
            return self._unavailable()
        if self.config.dry_run:
            return Observation(tool=self.name, ok=True, output=f"[dry-run] would move to ({x},{y})")
        self._backend.move(int(x), int(y))  # type: ignore[union-attr]
        return Observation(tool=self.name, ok=True, output=f"moved to ({x},{y})", data={"x": int(x), "y": int(y)})


class TypeTextTool(_InputTool):
    name = "type_text"
    description = "Type a string of text via the keyboard."

    def run(self, text: str = "", **_: Any) -> Observation:
        if not self.available:
            return self._unavailable()
        if self.config.dry_run:
            return Observation(tool=self.name, ok=True, output=f"[dry-run] would type {len(text)} chars")
        self._backend.type_text(str(text))  # type: ignore[union-attr]
        return Observation(tool=self.name, ok=True, output=f"typed {len(str(text))} chars", data={"length": len(str(text))})


class PressKeyTool(_InputTool):
    name = "press_key"
    description = "Press a single named key (e.g. 'enter', 'esc', 'tab')."

    def run(self, key: str = "", **_: Any) -> Observation:
        if not self.available:
            return self._unavailable()
        key = str(key).strip()
        if not key:
            return Observation(tool=self.name, ok=False, error="empty key")
        if self.config.dry_run:
            return Observation(tool=self.name, ok=True, output=f"[dry-run] would press {key!r}")
        self._backend.press_key(key)  # type: ignore[union-attr]
        return Observation(tool=self.name, ok=True, output=f"pressed {key}")


class HotkeyTool(_InputTool):
    name = "hotkey"
    description = "Press a key combination, e.g. keys='ctrl,c'."

    def run(self, keys: Any = "", **_: Any) -> Observation:
        if not self.available:
            return self._unavailable()
        if isinstance(keys, str):
            parts = [k.strip() for k in keys.split(",") if k.strip()]
        else:
            parts = [str(k).strip() for k in keys if str(k).strip()]
        if not parts:
            return Observation(tool=self.name, ok=False, error="no keys given")
        if self.config.dry_run:
            return Observation(tool=self.name, ok=True, output=f"[dry-run] would press {'+'.join(parts)}")
        self._backend.hotkey(*parts)  # type: ignore[union-attr]
        return Observation(tool=self.name, ok=True, output=f"pressed {'+'.join(parts)}")


class WaitTool(Tool):
    name = "wait"
    description = "Sleep for a number of seconds (useful for UI timing)."

    def run(self, seconds: float = 0.5, **_: Any) -> Observation:
        try:
            secs = float(seconds)
        except (TypeError, ValueError):
            return Observation(tool=self.name, ok=False, error=f"invalid seconds: {seconds!r}")
        secs = max(0.0, min(secs, 30.0))  # clamp to a sane ceiling
        if not self.config.dry_run:
            time.sleep(secs)
        return Observation(tool=self.name, ok=True, output=f"waited {secs}s", data={"seconds": secs})
