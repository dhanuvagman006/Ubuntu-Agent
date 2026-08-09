"""Safety layer.

Every ToolCall is evaluated before execution. The guard can:
  * hard-block an action (blocked pattern, escaping the workspace),
  * require confirmation for risky actions,
  * allow it through.

The confirmation callback lets a host application (CLI prompt, GUI dialog,
policy engine) decide interactively. By default confirmations are denied, which
keeps the agent safe-by-default when no human is wired in.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import Config
from .killswitch import KillSwitch, default_switch
from .types import Risk, ToolCall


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
