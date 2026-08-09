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
