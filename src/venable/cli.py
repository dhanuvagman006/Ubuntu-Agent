"""Command-line interface for Venable.

Usage:
    venable "run echo hello"                 # run an inline goal
    venable --file goal.txt                  # run a goal from a file
    venable --planner llm "open a browser"   # use the LLM planner
    venable --yes "run ls"                   # auto-approve risky actions
    venable --dry-run "run rm data.txt"      # simulate side effects
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .agent import Agent
from .audit import AuditLog
from .config import Config
from .planner import LLMPlanner, RuleBasedPlanner
from .safety import SafetyGuard
from .types import AgentResult, ToolCall, Risk


def _interactive_confirm(call: ToolCall, risk: Risk, reason: str) -> bool:
    prompt = f"  [confirm] {risk.value.upper()} action: {call.describe()} — approve? [y/N] "
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="venable", description="Venable AI Operating Agent")
    p.add_argument("goal", nargs="?", help="the goal/task (a mini task script)")
    p.add_argument("--file", "-f", type=Path, help="read the goal from a file")
    p.add_argument("--planner", choices=["rule", "llm"], default="rule")
    p.add_argument("--workspace", "-w", type=Path, help="workspace directory")
    p.add_argument("--max-steps", type=int, help="maximum number of steps")
    p.add_argument("--yes", "-y", action="store_true", help="auto-approve risky actions")
    p.add_argument("--dry-run", action="store_true", help="simulate side effects")
    p.add_argument("--audit", type=Path, help="write a JSONL audit log to this path")
    p.add_argument("--verbose", "-v", action="store_true", help="debug logging")
    return p


def _make_config(args: argparse.Namespace) -> Config:
    kwargs = {}
    if args.workspace:
        kwargs["workspace"] = args.workspace
    if args.max_steps:
        kwargs["max_steps"] = args.max_steps
    if args.dry_run:
        kwargs["dry_run"] = True
    if args.yes:
        kwargs["require_confirmation"] = False
    return Config(**kwargs)


def render(result: AgentResult) -> str:
    lines = [f"Goal: {result.goal.splitlines()[0] if result.goal else ''}"]
    for i, step in enumerate(result.steps, 1):
        status = "ok" if step.observation.ok else "FAIL"
        lines.append(f"  {i}. [{status}] {step.call.describe()}")
        out = step.observation.summary.replace("\n", "\n        ")
        lines.append(f"        {out}")
    verdict = "SUCCESS" if result.success else "INCOMPLETE"
    lines.append(f"Result: {verdict} — {result.message} ({result.num_steps} steps)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.file:
        goal = args.file.read_text(encoding="utf-8")
    elif args.goal:
        goal = args.goal
    else:
        print("error: provide a goal or --file", file=sys.stderr)
        return 2

    config = _make_config(args)
    planner = LLMPlanner() if args.planner == "llm" else RuleBasedPlanner()
    confirm = None if args.yes else _interactive_confirm
    guard = SafetyGuard(config, confirm=confirm)
    audit = AuditLog(args.audit) if args.audit else None
    agent = Agent(planner, config=config, guard=guard, audit=audit)

    result = agent.run(goal)
    print(render(result))
    if audit is not None:
        print(f"\nAudit log: {audit.count} entries written to {audit.path}")
    return 0 if result.success else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
