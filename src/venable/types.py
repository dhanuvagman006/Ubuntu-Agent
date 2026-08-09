"""Core domain types shared across Venable.

These are deliberately plain dataclasses so they serialize cleanly to logs and
so the rest of the system can stay decoupled from any particular LLM or GUI
backend.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class Risk(str, Enum):
    """How dangerous an action is, used by the safety layer."""

    SAFE = "safe"          # read-only, no side effects
    LOW = "low"            # writes inside the workspace
    MEDIUM = "medium"      # shell commands, network
    HIGH = "high"          # deletes, privilege escalation, anything irreversible


@dataclass(frozen=True)
class ToolCall:
    """A single action the agent wants to take."""

    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def describe(self) -> str:
        arg_str = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.tool}({arg_str})"


@dataclass
class Observation:
    """The result of executing a ToolCall."""

    tool: str
    ok: bool
    output: str = ""
    error: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    ts: float = field(default_factory=time.time)

    @property
    def summary(self) -> str:
        if self.ok:
            body = self.output.strip()
            return body if body else "(ok, no output)"
        return f"ERROR: {self.error.strip()}"


@dataclass
class Step:
    """One planner->action->observation cycle, kept for history/audit."""

    call: ToolCall
    observation: Observation


@dataclass
class AgentResult:
    """The outcome of running the agent toward a goal."""

    goal: str
    success: bool
    steps: list[Step] = field(default_factory=list)
    message: str = ""

    @property
    def num_steps(self) -> int:
        return len(self.steps)
