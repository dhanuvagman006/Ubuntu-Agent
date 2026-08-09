from venable.agent import Agent
from venable.config import Config, RetryPolicy
from venable.planner import ScriptedPlanner
from venable.safety import SafetyGuard, Verdict
from venable.tools.base import Tool, ToolRegistry
from venable.types import Observation, Risk, ToolCall


class FlakyTool(Tool):
    """Fails a set number of times, then succeeds."""

    name = "flaky"

    def __init__(self, config, fail_times):
        super().__init__(config)
        self.fail_times = fail_times
        self.attempts = 0

    def run(self, **args):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            return Observation(tool=self.name, ok=False, error=f"transient failure {self.attempts}")
        return Observation(tool=self.name, ok=True, output="recovered")


def _agent_with_flaky(config, fail_times):
    tool = FlakyTool(config, fail_times)
    reg = ToolRegistry([tool])
    # 'flaky' is an unknown tool to the guard -> MEDIUM; confirmation is off in fixture.
    guard = SafetyGuard(config, confirm=lambda c, r, x: True)
    agent = Agent(ScriptedPlanner([ToolCall("flaky", {})]), config=config, registry=reg, guard=guard)
    return agent, tool


def test_policy_applies_to():
    p = RetryPolicy(max_retries=2, tools=("shell",))
    assert p.applies_to("shell")
    assert not p.applies_to("write_file")
    p_all = RetryPolicy(max_retries=1, all_tools=True)
    assert p_all.applies_to("anything")
    p_none = RetryPolicy(max_retries=0, all_tools=True)
    assert not p_none.applies_to("anything")


def test_retry_recovers_after_failures(config):
    config.retry = RetryPolicy(max_retries=3, backoff_s=0.0, all_tools=True)
    agent, tool = _agent_with_flaky(config, fail_times=2)
    result = agent.run("do flaky thing")
    assert result.success
    obs = result.steps[0].observation
    assert obs.ok
    assert obs.data["attempts"] == 3  # 2 failures + 1 success
    assert tool.attempts == 3


def test_retry_gives_up_after_budget(config):
    config.retry = RetryPolicy(max_retries=1, backoff_s=0.0, all_tools=True)
    agent, tool = _agent_with_flaky(config, fail_times=5)
    result = agent.run("do flaky thing")
    obs = result.steps[0].observation
    assert not obs.ok
    assert obs.data["attempts"] == 2  # first + 1 retry, then give up
    assert tool.attempts == 2


def test_no_retry_when_policy_excludes_tool(config):
    config.retry = RetryPolicy(max_retries=3, backoff_s=0.0, tools=("shell",))
    agent, tool = _agent_with_flaky(config, fail_times=5)
    result = agent.run("do flaky thing")
    obs = result.steps[0].observation
    assert not obs.ok
    assert tool.attempts == 1  # 'flaky' not in retry set


def test_retry_records_each_attempt_to_audit(config, tmp_path):
    from venable.audit import AuditLog

    log = AuditLog(tmp_path / "retry.jsonl")
    config.retry = RetryPolicy(max_retries=2, backoff_s=0.0, all_tools=True)
    tool = FlakyTool(config, fail_times=1)
    reg = ToolRegistry([tool])
    guard = SafetyGuard(config, confirm=lambda c, r, x: True)
    agent = Agent(ScriptedPlanner([ToolCall("flaky", {})]), config=config, registry=reg, guard=guard, audit=log)
    agent.run("flaky")
    entries = log.entries()
    assert len(entries) == 2  # both attempts logged
    assert entries[0]["observation"]["ok"] is False
    assert entries[1]["observation"]["ok"] is True
