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
from .safety import PermissionBroker, SafetyGuard, Verdict
from .tools import ToolRegistry, default_registry
from .types import AgentResult, Observation, Risk, Step, ToolCall
from .world_state import (
    ElementInfo,
    WindowInfo,
    WorldSnapshot,
    WorldState,
)
from .killswitch import KillSwitch, KillSwitchEngaged, default_switch
from .memory import (
    EpisodicMemory,
    MemoryStore,
    PreferenceMemory,
    WorkingMemory,
)

__version__ = "0.8.0"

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
    "PermissionBroker",
    "Verdict",
    "ToolRegistry",
    "default_registry",
    "WorldState",
    "WorldSnapshot",
    "WindowInfo",
    "ElementInfo",
    "KillSwitch",
    "KillSwitchEngaged",
    "default_switch",
    "MemoryStore",
    "WorkingMemory",
    "EpisodicMemory",
    "PreferenceMemory",
    "AgentResult",
    "Observation",
    "Risk",
    "Step",
    "ToolCall",
    "__version__",
]
