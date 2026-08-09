"""The Venable agent loop.

Ties together a planner, a tool registry, and a safety guard:

    plan -> safety-gate -> execute -> observe -> repeat

The loop terminates when the planner emits ``done``, an action is blocked, the
step budget is exhausted, or an executed action fails (configurable).
"""
from __future__ import annotations

import logging
from typing import Optional

from .config import Config
from .planner import Planner
from .safety import SafetyGuard
from .tools import ToolRegistry, default_registry
from .types import AgentResult, Observation, Step, ToolCall

logger = logging.getLogger("venable.agent")


class Agent:
    def __init__(
        self,
        planner: Planner,
        config: Optional[Config] = None,
        registry: Optional[ToolRegistry] = None,
        guard: Optional[SafetyGuard] = None,
        stop_on_error: bool = False,
        audit=None,
    ) -> None:
        self.config = config or Config()
        self.planner = planner
        self.registry = registry or default_registry(self.config)
        self.guard = guard or SafetyGuard(self.config)
        self.stop_on_error = stop_on_error
        self.audit = audit

    def _execute(self, call: ToolCall) -> Observation:
        tool = self.registry.get(call.tool)
        if tool is None:
            return Observation(tool=call.tool, ok=False, error=f"unknown tool: {call.tool}")
        return tool.execute(call.args)

    def run(self, goal: str) -> AgentResult:
        result = AgentResult(goal=goal, success=False)

        for step_num in range(1, self.config.max_steps + 1):
            call = self.planner.next_action(goal, result.steps)
            logger.debug("step %d: planned %s", step_num, call.describe())

            if call.tool == "done":
                result.success = True
                result.message = call.reason or "planner signaled completion"
                return result

            verdict = self.guard.evaluate(call)
            if not verdict.allowed:
                obs = Observation(
                    tool=call.tool,
                    ok=False,
                    error=f"blocked by safety guard: {verdict.reason}",
                    data={"risk": verdict.risk.value, "blocked": True},
                )
                if self.audit is not None:
                    self.audit.record(step_num, call, verdict, obs)
                result.steps.append(Step(call=call, observation=obs))
                result.message = f"stopped: {obs.error}"
                return result

            obs = self._execute(call)
            if self.audit is not None:
                self.audit.record(step_num, call, verdict, obs)
            result.steps.append(Step(call=call, observation=obs))
            logger.debug("step %d: %s", step_num, obs.summary)

            if not obs.ok and self.stop_on_error:
                result.message = f"stopped on error: {obs.error}"
                return result

        result.message = f"reached step budget ({self.config.max_steps}) without done"
        return result
