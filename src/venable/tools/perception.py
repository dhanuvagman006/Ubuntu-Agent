"""Perception tools.

``ScreenshotTool`` is how an operating agent "sees" the screen. Real GUI
capture depends on a display server and optional libraries (pyautogui / mss),
which aren't present in every environment. Rather than fail hard, the tool
detects backend availability and returns a clear, structured observation. A
``backend`` can be injected for testing.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Optional

from ..config import Config
from ..types import Observation
from .base import Tool

# A backend is a callable(save_path) -> (width, height). It writes an image and
# returns its dimensions. None means "auto-detect".
Backend = Callable[[str], tuple[int, int]]


def _default_backend() -> Optional[Backend]:
    if not os.environ.get("DISPLAY") and os.name != "nt":
        return None  # no display server; headless
    try:
        import mss  # type: ignore
    except Exception:
        return None

    def _capture(save_path: str) -> tuple[int, int]:
        with mss.mss() as sct:  # pragma: no cover - requires display
            shot = sct.grab(sct.monitors[0])
            import mss.tools  # type: ignore

            mss.tools.to_png(shot.rgb, shot.size, output=save_path)
            return shot.size.width, shot.size.height

    return _capture


class ScreenshotTool(Tool):
    name = "screenshot"
    description = "Capture the current screen to a file in the workspace."

    def __init__(self, config: Config, backend: Optional[Backend] = None) -> None:
        super().__init__(config)
        self._backend = backend if backend is not None else _default_backend()

    @property
    def available(self) -> bool:
        return self._backend is not None

    def run(self, path: str = "screenshot.png", **_: Any) -> Observation:
        if not self.available:
            return Observation(
                tool=self.name,
                ok=False,
                error="no screen backend available (headless environment)",
                data={"available": False},
            )
        target = self.config.workspace / path
        width, height = self._backend(str(target))  # type: ignore[misc]
        return Observation(
            tool=self.name,
            ok=True,
            output=f"captured {width}x{height} screenshot to {path}",
            data={"width": width, "height": height, "path": str(target)},
        )


# A locator returns the center (x, y) of a match plus a confidence in [0, 1],
# or None when the target isn't found on screen.
Locator = Callable[[str, str], Optional[tuple[int, int, float]]]


def _default_locator() -> Optional[Locator]:
    if not os.environ.get("DISPLAY") and os.name != "nt":
        return None
    try:  # pragma: no cover - requires a display
        import pyautogui  # type: ignore
    except Exception:
        return None

    def _locate(kind: str, target: str) -> Optional[tuple[int, int, float]]:  # pragma: no cover
        if kind == "image":
            try:
                point = pyautogui.locateCenterOnScreen(target, confidence=0.8)
            except Exception:
                point = None
            if point is not None:
                return int(point.x), int(point.y), 0.8
            return None
        if kind == "text":
            try:
                import pytesseract  # type: ignore
                from PIL import Image  # type: ignore
            except Exception:
                return None
            shot = pyautogui.screenshot()
            data = pytesseract.image_to_data(shot, output_type=pytesseract.Output.DICT)
            for i, word in enumerate(data["text"]):
                if target.lower() in word.lower() and word.strip():
                    cx = data["left"][i] + data["width"][i] // 2
                    cy = data["top"][i] + data["height"][i] // 2
                    conf = max(0.0, float(data.get("conf", ["0"])[i]) / 100.0)
                    return cx, cy, conf
            return None
        return None

    return _locate


class FindOnScreenTool(Tool):
    """Locate a target on screen and return its coordinates.

    Two match kinds:
      * ``image`` — a template image file (path in the workspace) matched
        against the screen.
      * ``text`` — a substring located via OCR.

    Closing the perception loop: the returned ``x``/``y`` in ``data`` can be fed
    straight into a ``click`` action by a reactive planner.
    """

    name = "find_on_screen"
    description = "Find a target (image template or text) on screen; return its coordinates."

    def __init__(self, config: Config, locator: Optional[Locator] = None) -> None:
        super().__init__(config)
        self._locator = locator if locator is not None else _default_locator()

    @property
    def available(self) -> bool:
        return self._locator is not None

    def run(self, target: str = "", kind: str = "text", **_: Any) -> Observation:
        if not self.available:
            return Observation(
                tool=self.name,
                ok=False,
                error="no screen locator available (headless environment)",
                data={"available": False, "found": False},
            )
        target = str(target).strip()
        if not target:
            return Observation(tool=self.name, ok=False, error="empty target", data={"found": False})
        if kind not in {"text", "image"}:
            return Observation(tool=self.name, ok=False, error=f"invalid kind: {kind}", data={"found": False})

        result = self._locator(kind, target)  # type: ignore[misc]
        if result is None:
            return Observation(
                tool=self.name,
                ok=False,
                error=f"{kind} target not found: {target!r}",
                data={"found": False},
            )
        x, y, confidence = result
        return Observation(
            tool=self.name,
            ok=True,
            output=f"found {kind} {target!r} at ({x},{y}) confidence={confidence:.2f}",
            data={"found": True, "x": int(x), "y": int(y), "confidence": float(confidence)},
        )
