"""Venable — an AI Operating Agent.

A desktop agent that can operate the computer through a safety-gated tool loop,
not just chat. Public API is re-exported here for convenience.
"""
from __future__ import annotations

from .agent import Agent
from .audit import AuditLog
from .config import Config
from .planner import LLMPlanner, Planner, RuleBasedPlanner, ScriptedPlanner
from .safety import SafetyGuard, Verdict
from .tools import ToolRegistry, default_registry
from .types import AgentResult, Observation, Risk, Step, ToolCall

__version__ = "0.2.0"

__all__ = [
    "Agent",
    "AuditLog",
    "Config",
    "Planner",
    "ScriptedPlanner",
    "RuleBasedPlanner",
    "LLMPlanner",
    "SafetyGuard",
    "Verdict",
    "ToolRegistry",
    "default_registry",
    "AgentResult",
    "Observation",
    "Risk",
    "Step",
    "ToolCall",
    "__version__",
]
