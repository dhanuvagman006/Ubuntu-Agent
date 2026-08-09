from venable.agent import Agent
from venable.planner import RuleBasedPlanner, ScriptedPlanner
from venable.safety import SafetyGuard
from venable.types import ToolCall


def test_agent_completes_scripted_goal(config):
    steps = [
        ToolCall("write_file", {"path": "hello.txt", "content": "hi"}),
        ToolCall("read_file", {"path": "hello.txt"}),
    ]
    agent = Agent(ScriptedPlanner(steps), config=config)
    result = agent.run("write and read")
    assert result.success
    assert result.num_steps == 2
    assert result.steps[1].observation.output == "hi"


def test_agent_runs_rule_based_task(config):
    goal = """
    write report.txt :: Venable operational
    read report.txt
    list .
    """
    agent = Agent(RuleBasedPlanner(), config=config)
    result = agent.run(goal)
    assert result.success
    assert (config.workspace / "report.txt").exists()
    assert any("Venable operational" in s.observation.output for s in result.steps)


def test_agent_blocks_dangerous_action(config):
    agent = Agent(ScriptedPlanner([ToolCall("shell", {"command": "rm -rf /"})]), config=config)
    result = agent.run("destroy")
    assert not result.success
    assert result.steps[0].observation.data.get("blocked")
    assert "safety guard" in result.steps[0].observation.error


def test_agent_confirmation_blocks_without_approval():
    from venable.config import Config

    cfg = Config(require_confirmation=True)
    guard = SafetyGuard(cfg)  # denies by default
    agent = Agent(ScriptedPlanner([ToolCall("shell", {"command": "echo hi"})]), config=cfg, guard=guard)
    result = agent.run("say hi")
    assert not result.success
    assert result.steps[0].observation.data.get("blocked")


def test_agent_stops_on_error_when_configured(config):
    steps = [
        ToolCall("read_file", {"path": "missing.txt"}),
        ToolCall("write_file", {"path": "after.txt", "content": "x"}),
    ]
    agent = Agent(ScriptedPlanner(steps), config=config, stop_on_error=True)
    result = agent.run("read then write")
    assert not result.success
    assert result.num_steps == 1
    assert not (config.workspace / "after.txt").exists()


def test_agent_unknown_tool(config):
    agent = Agent(ScriptedPlanner([ToolCall("fly", {})]), config=config)
    result = agent.run("fly")
    # 'fly' classifies as MEDIUM; with confirmation off it executes and reports unknown tool.
    assert not result.steps[0].observation.ok
    assert "unknown tool" in result.steps[0].observation.error


def test_agent_respects_step_budget(config):
    config.max_steps = 3
    # A planner that never says done.
    class Loop:
        def next_action(self, goal, history):
            return ToolCall("list_dir", {"path": "."})

    agent = Agent(Loop(), config=config)
    result = agent.run("loop forever")
    assert not result.success
    assert result.num_steps == 3
    assert "step budget" in result.message
