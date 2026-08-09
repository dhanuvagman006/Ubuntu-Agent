"""Safety layer.

Actuator calls never execute directly. They pass through a single mandatory
``PermissionBroker`` that is the only path to running a tool. For each call the
broker consults, in order:

  * the **kill switch** — engaged means deny everything;
  * **risk classification** — how dangerous the action is;
  * **policy** — blocked-pattern denylist, workspace confinement, and
    confirmation gating for risky actions.

Only if all of these permit does the broker execute the tool (with retry). The
risk/kill-switch/policy checks live in ``SafetyGuard.evaluate``; the broker wraps
that decision around execution so nothing runs ungated.

The confirmation callback lets a host application (CLI prompt, GUI dialog, policy
engine) decide interactively. By default confirmations are denied, which keeps
the agent safe-by-default when no human is wired in.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from .config import Config, RetryPolicy
from .killswitch import KillSwitch, default_switch
from .types import Observation, Risk, ToolCall

if TYPE_CHECKING:
    from .audit import AuditLog
    from .tools import ToolRegistry


@dataclass
class Verdict:
    allowed: bool
    risk: Risk
    reason: str = ""


ConfirmCallback = Callable[[ToolCall, Risk, str], bool]


def _deny(_call: ToolCall, _risk: Risk, _reason: str) -> bool:
    return False


class SafetyGuard:
    def __init__(
        self,
        config: Config,
        confirm: Optional[ConfirmCallback] = None,
        killswitch: Optional[KillSwitch] = None,
    ) -> None:
        self.config = config
        self.confirm = confirm or _deny
        self.killswitch = killswitch if killswitch is not None else default_switch()
        self._blocked = [re.compile(p) for p in config.blocked_patterns]

    def classify(self, call: ToolCall) -> Risk:
        """Assign a risk level to a tool call."""
        if call.tool == "shell":
            cmd = str(call.args.get("command", ""))
            if re.search(r"\brm\b|\bmv\b|\bdd\b|\bmkfs\b|sudo\b", cmd):
                return Risk.HIGH
            return Risk.MEDIUM
        if call.tool == "write_file":
            return Risk.LOW
        if call.tool == "delete_file":
            return Risk.HIGH
        # Input tools operate the live machine and can trigger arbitrary UI
        # actions, so they carry medium risk.
        if call.tool in {"click", "move_mouse", "type_text", "press_key", "hotkey"}:
            return Risk.MEDIUM
        if call.tool in {"read_file", "list_dir", "screenshot", "find_on_screen", "wait", "done"}:
            return Risk.SAFE
        # Unknown tools are treated conservatively.
        return Risk.MEDIUM

    def _blocked_reason(self, call: ToolCall) -> Optional[str]:
        text = call.args.get("command", "") if call.tool == "shell" else ""
        for pattern in self._blocked:
            if pattern.search(str(text)):
                return f"matches blocked pattern: {pattern.pattern}"
        # Path-based tools must stay in the workspace. Relative paths are
        # interpreted relative to the workspace (matching how the tools resolve
        # them), so only genuine escapes are flagged.
        for key in ("path", "src", "dst"):
            if key in call.args:
                raw = str(call.args[key])
                p = Path(raw)
                if not p.is_absolute():
                    p = self.config.workspace / p
                if not self.config.contains(p):
                    return f"path {raw} escapes workspace {self.config.workspace}"
        return None

    def evaluate(self, call: ToolCall) -> Verdict:
        # Kill switch is checked first: when engaged, nothing is permitted,
        # regardless of the action's own risk. This is the permission chokepoint.
        if self.killswitch.is_engaged():
            return Verdict(
                allowed=False,
                risk=Risk.HIGH,
                reason=f"kill switch engaged: {self.killswitch.reason}",
            )

        risk = self.classify(call)

        blocked = self._blocked_reason(call)
        if blocked is not None:
            return Verdict(allowed=False, risk=Risk.HIGH, reason=blocked)

        needs_confirm = self.config.require_confirmation and risk in {
            Risk.MEDIUM,
            Risk.HIGH,
        }
        if needs_confirm:
            approved = self.confirm(call, risk, f"{risk.value} risk action")
            if not approved:
                return Verdict(
                    allowed=False,
                    risk=risk,
                    reason="not approved by confirmation policy",
                )
        return Verdict(allowed=True, risk=risk)

class PermissionBroker:
    """The single mandatory chokepoint for executing actuator calls.

    Nothing runs a tool except this broker. ``execute`` evaluates the call
    through the ``SafetyGuard`` (kill switch, then risk classification, then
    policy) and only runs the tool if permitted. A denied call yields a blocked
    Observation and is never executed. Every attempt — blocked or run, including
    retries — is recorded to the audit log, so the permission decision and its
    result are captured at the same point they are enforced.
    """

    def __init__(
        self,
        registry: "ToolRegistry",
        guard: SafetyGuard,
        audit: Optional["AuditLog"] = None,
        retry: Optional[RetryPolicy] = None,
    ) -> None:
        self.registry = registry
        self.guard = guard
        self.audit = audit
        self.retry = retry if retry is not None else RetryPolicy()

    def evaluate(self, call: ToolCall) -> Verdict:
        """Expose the permission decision without executing (dry check)."""
        return self.guard.evaluate(call)

    def execute(self, call: ToolCall, step_num: int = 1) -> Observation:
        """Gate then run. The only way an actuator ever executes."""
        verdict = self.guard.evaluate(call)
        if not verdict.allowed:
            obs = Observation(
                tool=call.tool,
                ok=False,
                error=f"blocked by safety guard: {verdict.reason}",
                data={"risk": verdict.risk.value, "blocked": True},
            )
            self._audit(step_num, call, verdict, obs)
            return obs
        return self._run_with_retry(step_num, call, verdict)

    # -- internals ----------------------------------------------------------
    def _run_once(self, call: ToolCall) -> Observation:
        tool = self.registry.get(call.tool)
        if tool is None:
            return Observation(tool=call.tool, ok=False, error=f"unknown tool: {call.tool}")
        return tool.execute(call.args)

    def _run_with_retry(self, step_num: int, call: ToolCall, verdict: Verdict) -> Observation:
        attempt = 0
        while True:
            attempt += 1
            obs = self._run_once(call)
            obs.data["attempt"] = attempt
            self._audit(step_num, call, verdict, obs)

            can_retry = (
                not obs.ok
                and self.retry.applies_to(call.tool)
                and attempt <= self.retry.max_retries
            )
            if not can_retry:
                obs.data["attempts"] = attempt
                return obs
            if self.retry.backoff_s:
                time.sleep(self.retry.backoff_s * attempt)

    def _audit(self, step_num, call, verdict, obs) -> None:
        if self.audit is not None:
            self.audit.record(step_num, call, verdict, obs)
