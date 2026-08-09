"""Tool base class and registry."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable

from ..config import Config
from ..types import Observation


class Tool(ABC):
    """A capability the agent can invoke.

    Subclasses declare a ``name`` and implement ``run``. ``run`` receives the
    already-parsed args and must return an Observation. Timing and top-level
    exception capture are handled by ``execute`` so subclasses stay simple.
    """

    name: str = ""
    description: str = ""

    def __init__(self, config: Config) -> None:
        self.config = config

    @abstractmethod
    def run(self, **args: Any) -> Observation: ...

    def execute(self, args: Dict[str, Any]) -> Observation:
        start = time.perf_counter()
        try:
            obs = self.run(**args)
        except TypeError as exc:
            obs = Observation(tool=self.name, ok=False, error=f"bad arguments: {exc}")
        except Exception as exc:  # noqa: BLE001 - tools must never crash the loop
            obs = Observation(tool=self.name, ok=False, error=f"{type(exc).__name__}: {exc}")
        obs.duration_s = time.perf_counter() - start
        return obs


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: Dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError(f"{tool!r} has no name")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
