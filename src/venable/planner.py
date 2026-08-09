"""Planners decide the next action given a goal and history.

Three implementations ship:

* ``ScriptedPlanner`` replays a fixed list of ToolCalls. Deterministic, ideal
  for automation and tests.
* ``RuleBasedPlanner`` parses a tiny line-oriented task language into actions,
  so natural-ish goals work with no model or network.
* ``LLMPlanner`` (optional) asks an Anthropic model for the next JSON action.

A planner signals completion by returning a ToolCall with tool ``"done"``.
"""
from __future__ import annotations

import json
import shlex
from typing import List, Protocol, Sequence

from .types import Observation, Step, ToolCall

DONE = ToolCall(tool="done", reason="goal complete")


class Planner(Protocol):
    def next_action(self, goal: str, history: Sequence[Step]) -> ToolCall: ...


class ScriptedPlanner:
    """Replays a predetermined list of actions, then signals done."""

    def __init__(self, steps: Sequence[ToolCall]) -> None:
        self._steps: List[ToolCall] = list(steps)

    def next_action(self, goal: str, history: Sequence[Step]) -> ToolCall:
        idx = len(history)
        if idx < len(self._steps):
            return self._steps[idx]
        return DONE


class RuleBasedPlanner:
    """Parse a small line-oriented task language into actions.

    Supported verbs (one action per non-empty line):

        list [PATH]
        read PATH
        write PATH :: CONTENT
        run SHELL COMMAND...
        screenshot [PATH]
        delete PATH
        done

    Lines beginning with ``#`` are comments. The planner walks the goal line by
    line, emitting one action per agent step.
    """

    def __init__(self) -> None:
        self._plan: List[ToolCall] | None = None

    def _compile(self, goal: str) -> List[ToolCall]:
        actions: List[ToolCall] = []
        for raw in goal.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            verb, _, rest = line.partition(" ")
            rest = rest.strip()
            verb = verb.lower()

            if verb == "list":
                actions.append(ToolCall("list_dir", {"path": rest or "."}, reason=line))
            elif verb == "read":
                actions.append(ToolCall("read_file", {"path": rest}, reason=line))
            elif verb == "write":
                path, sep, content = rest.partition("::")
                if not sep:
                    raise ValueError(f"write needs '::' separator: {line!r}")
                actions.append(
                    ToolCall("write_file", {"path": path.strip(), "content": content.strip()}, reason=line)
                )
            elif verb == "run":
                actions.append(ToolCall("shell", {"command": rest}, reason=line))
            elif verb == "screenshot":
                actions.append(ToolCall("screenshot", {"path": rest or "screenshot.png"}, reason=line))
            elif verb == "delete":
                actions.append(ToolCall("delete_file", {"path": rest}, reason=line))
            elif verb == "click":
                parts = rest.split()
                if len(parts) < 2:
                    raise ValueError(f"click needs X Y coords: {line!r}")
                args = {"x": int(parts[0]), "y": int(parts[1])}
                if len(parts) >= 3:
                    args["button"] = parts[2]
                actions.append(ToolCall("click", args, reason=line))
            elif verb == "move":
                parts = rest.split()
                if len(parts) < 2:
                    raise ValueError(f"move needs X Y coords: {line!r}")
                actions.append(ToolCall("move_mouse", {"x": int(parts[0]), "y": int(parts[1])}, reason=line))
            elif verb == "type":
                actions.append(ToolCall("type_text", {"text": rest}, reason=line))
            elif verb == "key":
                actions.append(ToolCall("press_key", {"key": rest}, reason=line))
            elif verb == "hotkey":
                actions.append(ToolCall("hotkey", {"keys": rest}, reason=line))
            elif verb == "wait":
                actions.append(ToolCall("wait", {"seconds": float(rest or "0.5")}, reason=line))
            elif verb == "done":
                actions.append(DONE)
            else:
                raise ValueError(f"unknown verb {verb!r} in line: {line!r}")
        return actions

    def next_action(self, goal: str, history: Sequence[Step]) -> ToolCall:
        if self._plan is None:
            self._plan = self._compile(goal)
        idx = len(history)
        if idx < len(self._plan):
            return self._plan[idx]
        return DONE


class ReactivePlanner:
    """A see-find-act planner that branches on prior observations.

    It drives the canonical GUI loop: look at the screen, find a target, and
    click it where it was found — reading the coordinates out of the
    ``find_on_screen`` observation rather than hard-coding them. If the target
    isn't found it retries up to ``max_attempts`` (re-screenshotting each time),
    then gives up.

    The goal string is the target to locate. Prefix with ``image:`` to match an
    image template instead of OCR text (e.g. ``image:button.png``).
    """

    def __init__(self, max_attempts: int = 3) -> None:
        self.max_attempts = max_attempts

    @staticmethod
    def _parse_target(goal: str) -> tuple[str, str]:
        goal = goal.strip()
        if goal.startswith("image:"):
            return "image", goal[len("image:"):].strip()
        return "text", goal

    def next_action(self, goal: str, history: Sequence[Step]) -> ToolCall:
        kind, target = self._parse_target(goal)

        if not history:
            return ToolCall("screenshot", {"path": "reactive.png"}, reason="perceive screen")

        last = history[-1]
        tool = last.call.tool
        obs = last.observation

        if tool == "screenshot":
            return ToolCall(
                "find_on_screen",
                {"target": target, "kind": kind},
                reason=f"locate {target!r}",
            )

        if tool == "find_on_screen":
            if obs.ok and obs.data.get("found"):
                x, y = obs.data["x"], obs.data["y"]
                return ToolCall("click", {"x": x, "y": y}, reason=f"click located target at ({x},{y})")
            # Not found: count how many find attempts we've made and retry or give up.
            attempts = sum(1 for s in history if s.call.tool == "find_on_screen")
            if attempts < self.max_attempts:
                return ToolCall("screenshot", {"path": "reactive.png"}, reason="re-perceive and retry")
            return ToolCall("done", reason=f"target {target!r} not found after {attempts} attempts")

        if tool == "click":
            return ToolCall("done", reason="target clicked")

        return DONE


class LLMPlanner:
    """Ask an Anthropic model for the next action as JSON.

    Kept import-light: the anthropic client is only imported when used, so the
    rest of the system (and the test suite) never depends on it.
    """

    SYSTEM = (
        "You are Venable, an operating agent. Given a GOAL and the history of "
        "actions and observations, respond with a single JSON object for the "
        "next action: {\"tool\": <name>, \"args\": {..}, \"reason\": <str>}. "
        "Use tool \"done\" when the goal is achieved. Respond with JSON only."
    )

    def __init__(self, model: str = "claude-sonnet-4-6", client=None) -> None:
        self.model = model
        self._client = client

    def _get_client(self):
        if self._client is None:
            import anthropic  # type: ignore

            self._client = anthropic.Anthropic()
        return self._client

    def _render_history(self, history: Sequence[Step]) -> str:
        lines = []
        for i, step in enumerate(history, 1):
            lines.append(f"{i}. {step.call.describe()} -> {step.observation.summary}")
        return "\n".join(lines) or "(no actions yet)"

    def next_action(self, goal: str, history: Sequence[Step]) -> ToolCall:
        prompt = f"GOAL:\n{goal}\n\nHISTORY:\n{self._render_history(history)}\n\nNext action JSON:"
        client = self._get_client()
        resp = client.messages.create(
            model=self.model,
            max_tokens=512,
            system=self.SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        return self._parse(text)

    @staticmethod
    def _parse(text: str) -> ToolCall:
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.partition("\n")[2] if "\n" in text else text
        obj = json.loads(text)
        return ToolCall(
            tool=obj["tool"],
            args=obj.get("args", {}),
            reason=obj.get("reason", ""),
        )
