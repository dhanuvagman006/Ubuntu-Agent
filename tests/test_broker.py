from venable.audit import AuditLog
from venable.config import RetryPolicy
from venable.killswitch import KillSwitch
from venable.safety import PermissionBroker, SafetyGuard
from venable.tools.base import Tool, ToolRegistry
from venable.tools.files import ReadFileTool, WriteFileTool
from venable.tools.shell import ShellTool
from venable.types import Observation, ToolCall


def _broker(config, tools, confirm=lambda *a: True, killswitch=None, audit=None, retry=None):
    reg = ToolRegistry(tools)
    guard = SafetyGuard(config, confirm=confirm, killswitch=killswitch)
    return PermissionBroker(reg, guard, audit=audit, retry=retry), guard


def test_broker_executes_allowed_action(config):
    broker, _ = _broker(config, [WriteFileTool(config), ReadFileTool(config)])
    obs = broker.execute(ToolCall("write_file", {"path": "a.txt", "content": "hi"}))
    assert obs.ok
    assert (config.workspace / "a.txt").read_text() == "hi"


def test_broker_blocks_dangerous_pattern(config):
    broker, _ = _broker(config, [ShellTool(config)])
    obs = broker.execute(ToolCall("shell", {"command": "rm -rf /"}))
    assert not obs.ok
    assert obs.data["blocked"] is True
    assert "safety guard" in obs.error


def test_broker_denies_all_when_killswitch_engaged(config):
    ks = KillSwitch()
    broker, _ = _broker(config, [ReadFileTool(config)], killswitch=ks)
    ks.trip("emergency")
    obs = broker.execute(ToolCall("read_file", {"path": "a.txt"}))
    assert not obs.ok
    assert obs.data["blocked"] is True
    assert "kill switch engaged" in obs.error


def test_broker_never_executes_denied_action(config):
    """A blocked write must not touch the filesystem."""
    ks = KillSwitch()
    broker, _ = _broker(config, [WriteFileTool(config)], killswitch=ks)
    ks.trip("stop")
    broker.execute(ToolCall("write_file", {"path": "nope.txt", "content": "x"}))
    assert not (config.workspace / "nope.txt").exists()


def test_broker_confirmation_denial_blocks(config):
    # require_confirmation on; confirm callback denies.
    from venable.config import Config

    cfg = Config(workspace=config.workspace, require_confirmation=True)
    broker, _ = _broker(cfg, [ShellTool(cfg)], confirm=lambda *a: False)
    obs = broker.execute(ToolCall("shell", {"command": "echo hi"}))
    assert not obs.ok
    assert obs.data["blocked"] is True


def test_broker_unknown_tool(config):
    broker, _ = _broker(config, [])
    obs = broker.execute(ToolCall("nonexistent", {}))
    assert not obs.ok
    assert "unknown tool" in obs.error


def test_broker_records_blocked_and_allowed_to_audit(config, tmp_path):
    ks = KillSwitch()
    log = AuditLog(tmp_path / "broker.jsonl")
    broker, _ = _broker(config, [WriteFileTool(config)], killswitch=ks, audit=log)
    broker.execute(ToolCall("write_file", {"path": "a.txt", "content": "x"}), step_num=1)
    ks.trip("stop")
    broker.execute(ToolCall("write_file", {"path": "b.txt", "content": "y"}), step_num=2)
    entries = log.entries()
    assert len(entries) == 2
    assert entries[0]["decision"] == "allowed"
    assert entries[1]["decision"] == "denied"


class FlakyTool(Tool):
    name = "flaky"

    def __init__(self, config, fail_times):
        super().__init__(config)
        self.fail_times = fail_times
        self.attempts = 0

    def run(self, **args):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            return Observation(tool=self.name, ok=False, error="transient")
        return Observation(tool=self.name, ok=True, output="ok")


def test_broker_retries_per_policy(config):
    tool = FlakyTool(config, fail_times=2)
    broker, _ = _broker(
        config, [tool], retry=RetryPolicy(max_retries=3, backoff_s=0.0, all_tools=True)
    )
    obs = broker.execute(ToolCall("flaky", {}))
    assert obs.ok
    assert obs.data["attempts"] == 3
    assert tool.attempts == 3


def test_broker_evaluate_does_not_execute(config):
    """evaluate() is a dry check — it must not run the tool."""
    broker, _ = _broker(config, [WriteFileTool(config)])
    verdict = broker.evaluate(ToolCall("write_file", {"path": "dry.txt", "content": "x"}))
    assert verdict.allowed
    assert not (config.workspace / "dry.txt").exists()


def test_agent_uses_broker_as_sole_execution_path(config):
    """The agent must not carry its own execute methods; the broker is it."""
    from venable.agent import Agent
    from venable.planner import ScriptedPlanner

    agent = Agent(ScriptedPlanner([]), config=config)
    assert isinstance(agent.broker, PermissionBroker)
    assert not hasattr(agent, "_execute")
    assert not hasattr(agent, "_execute_with_retry")


def test_agent_delegates_execution_to_injected_broker(config):
    """A custom broker passed to the agent is the one that runs."""
    from venable.agent import Agent
    from venable.planner import ScriptedPlanner

    calls = []

    class SpyBroker(PermissionBroker):
        def execute(self, call, step_num=1):
            calls.append((call.tool, step_num))
            return super().execute(call, step_num)

    reg = ToolRegistry([WriteFileTool(config)])
    guard = SafetyGuard(config, confirm=lambda *a: True)
    spy = SpyBroker(reg, guard)
    agent = Agent(ScriptedPlanner([ToolCall("write_file", {"path": "z.txt", "content": "1"})]), config=config, broker=spy)
    agent.run("write via spy")
    assert calls == [("write_file", 1)]
    assert (config.workspace / "z.txt").read_text() == "1"
