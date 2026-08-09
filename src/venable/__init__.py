"""Venable — an AI Operating Agent.

A desktop agent that can operate the computer through a safety-gated tool loop,
not just chat. Public API is re-exported here for convenience.
"""
from __future__ import annotations

from .agent import Agent
from .audit import AuditLog
from .config import Config, RetryPolicy
from .planner import (
    LLMPlanner,
    Planner,
    ReactivePlanner,
    RuleBasedPlanner,
    ScriptedPlanner,
)
from .safety import SafetyGuard, Verdict
from .tools import ToolRegistry, default_registry
from .types import AgentResult, Observation, Risk, Step, ToolCall
from .world_state import (
    ElementInfo,
    WindowInfo,
    WorldSnapshot,
    WorldState,
)

__version__ = "0.4.0"

__all__ = [
    "Agent",
    "AuditLog",
    "Config",
    "RetryPolicy",
    "Planner",
    "ScriptedPlanner",
    "RuleBasedPlanner",
    "ReactivePlanner",
    "LLMPlanner",
    "SafetyGuard",
    "Verdict",
    "ToolRegistry",
    "default_registry",
    "WorldState",
    "WorldSnapshot",
    "WindowInfo",
    "ElementInfo",
    "AgentResult",
    "Observation",
    "Risk",
    "Step",
    "ToolCall",
    "__version__",
]
