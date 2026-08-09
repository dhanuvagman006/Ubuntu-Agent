"""The Venable agent loop.

Ties together a planner, a tool registry, and a safety guard:

    plan -> safety-gate -> execute -> observe -> repeat

The loop terminates when the planner emits ``done``, an action is blocked, the
step budget is exhausted, or an executed action fails (configurable).
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from .config import Config
from .planner import Planner
from .safety import SafetyGuard, Verdict
from .tools import ToolRegistry, default_registry
from .types import AgentResult, Observation, Step, ToolCall
from .world_state import WorldState
from .audit import AuditLog
from .killswitch import KillSwitch, default_switch

logger = logging.getLogger("venable.agent")


class Agent:
    def __init__(
        self,
        planner: Planner,
        config: Optional[Config] = None,
        registry: Optional[ToolRegistry] = None,
        guard: Optional[SafetyGuard] = None,
        stop_on_error: bool = False,
        audit: Optional[AuditLog] = None,
        world_state: Optional[WorldState] = None,
        killswitch: Optional[KillSwitch] = None,
    ) -> None:
        self.config = config or Config()
        self.planner = planner
        self.registry = registry or default_registry(self.config)
        self.killswitch = killswitch if killswitch is not None else default_switch()
        # An auto-created guard shares the agent's kill switch so an external
        # trip is enforced at the chokepoint too.
        self.guard = guard or SafetyGuard(self.config, killswitch=self.killswitch)
        self.stop_on_error = stop_on_error
        # Always keep an audit trail. With no file path this is in-memory, so
        # every action is recorded and reachable via ``agent.audit.entries()``.
        self.audit = audit if audit is not None else AuditLog()
        self.world_state = world_state or WorldState()
        # Let a world-state-aware planner read live perception.
        bind = getattr(self.planner, "bind_world_state", None)
        if callable(bind):
            bind(self.world_state)

    def _execute(self, call: ToolCall) -> Observation:
        tool = self.registry.get(call.tool)
        if tool is None:
            return Observation(tool=call.tool, ok=False, error=f"unknown tool: {call.tool}")
        return tool.execute(call.args)

    def _execute_with_retry(
        self, step_num: int, call: ToolCall, verdict: Verdict
    ) -> Observation:
        """Execute a call, retrying failures per the configured RetryPolicy.

        Every attempt (including retries) is recorded to the audit log so the
        trail reflects what actually happened on the machine.
        """
        policy = self.config.retry
        attempt = 0
        while True:
            attempt += 1
            obs = self._execute(call)
            obs.data["attempt"] = attempt
            self.audit.record(step_num, call, verdict, obs)

            can_retry = (
                not obs.ok
                and policy.applies_to(call.tool)
                and attempt <= policy.max_retries
            )
            if not can_retry:
                obs.data["attempts"] = attempt
                return obs

            logger.debug("step %d: attempt %d failed, retrying", step_num, attempt)
            if policy.backoff_s:
                time.sleep(policy.backoff_s * attempt)

    def run(self, goal: str) -> AgentResult:
        result = AgentResult(goal=goal, success=False)

        for step_num in range(1, self.config.max_steps + 1):
            # Emergency stop: halt the loop immediately, before planning or
            # executing anything further.
            if self.killswitch.is_engaged():
                result.message = f"halted by kill switch: {self.killswitch.reason}"
                return result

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
                self.audit.record(step_num, call, verdict, obs)
                self.world_state.ingest_observation(obs)
                result.steps.append(Step(call=call, observation=obs))
                result.message = f"stopped: {obs.error}"
                return result

            obs = self._execute_with_retry(step_num, call, verdict)
            self.world_state.ingest_observation(obs)
            result.steps.append(Step(call=call, observation=obs))
            logger.debug("step %d: %s", step_num, obs.summary)

            if not obs.ok and self.stop_on_error:
                result.message = f"stopped on error: {obs.error}"
                return result

        result.message = f"reached step budget ({self.config.max_steps}) without done"
        return result
