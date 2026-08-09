"""The Venable agent loop.

Ties together a planner and a permission broker:

    plan -> broker (gate + execute) -> observe -> repeat

All execution flows through the ``PermissionBroker``; the agent never runs a
tool itself. The loop terminates when the planner emits ``done``, an action is
blocked, the kill switch is engaged, the step budget is exhausted, or an
executed action fails (configurable).
"""
from __future__ import annotations

import logging
from typing import Optional

from .config import Config
from .planner import Planner
from .safety import PermissionBroker, SafetyGuard
from .tools import ToolRegistry, default_registry
from .types import AgentResult, Step
from .world_state import WorldState
from .audit import AuditLog
from .killswitch import KillSwitch, default_switch
from .memory import MemoryStore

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
        broker: Optional[PermissionBroker] = None,
        memory: Optional[MemoryStore] = None,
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
        self.memory = memory if memory is not None else MemoryStore()
        # The single mandatory execution chokepoint. The agent holds no other
        # path to running a tool.
        self.broker = broker if broker is not None else PermissionBroker(
            registry=self.registry,
            guard=self.guard,
            audit=self.audit,
            retry=self.config.retry,
        )
        # Let world-state-aware and memory-aware planners read live context.
        bind_ws = getattr(self.planner, "bind_world_state", None)
        if callable(bind_ws):
            bind_ws(self.world_state)
        bind_mem = getattr(self.planner, "bind_memory", None)
        if callable(bind_mem):
            bind_mem(self.memory)

    def run(self, goal: str) -> AgentResult:
        # Fresh scratch for this run; episodic + preferences persist across runs.
        self.memory.new_run()
        result = self._run_loop(goal)
        # Record the task outcome to episodic memory (learning across runs).
        self.memory.episodic.record_task(goal, result)
        return result

    def _run_loop(self, goal: str) -> AgentResult:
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

            # Every actuator call goes through the broker: gate + execute.
            obs = self.broker.execute(call, step_num)
            self.world_state.ingest_observation(obs)
            result.steps.append(Step(call=call, observation=obs))
            logger.debug("step %d: %s", step_num, obs.summary)

            if obs.data.get("blocked"):
                result.message = f"stopped: {obs.error}"
                return result

            if not obs.ok and self.stop_on_error:
                result.message = f"stopped on error: {obs.error}"
                return result

        result.message = f"reached step budget ({self.config.max_steps}) without done"
        return result
