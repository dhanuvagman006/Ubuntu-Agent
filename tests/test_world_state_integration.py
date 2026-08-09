from venable.agent import Agent
from venable.planner import ScriptedPlanner
from venable.safety import SafetyGuard
from venable.tools.base import Tool, ToolRegistry
from venable.types import Observation, Step, ToolCall
from venable.world_state import WorldState


class ObserveTool(Tool):
    """A perception tool that reports world-state fields in its data."""

    name = "observe"

    def run(self, **args):
        return Observation(
            tool=self.name,
            ok=True,
            output="observed",
            data={
                "active_window": {"title": "Settings", "app": "gnome-control-center"},
                "screen_text": "Bluetooth is On",
            },
        )


def test_agent_populates_world_state(config):
    reg = ToolRegistry([ObserveTool(config)])
    guard = SafetyGuard(config, confirm=lambda *a: True)
    agent = Agent(ScriptedPlanner([ToolCall("observe", {})]), config=config, registry=reg, guard=guard)
    agent.run("look around")

    snap = agent.world_state.snapshot()
    assert snap.active_window.title == "Settings"
    assert snap.text_contains("bluetooth")
    assert snap.last_observation.tool == "observe"


def test_agent_ingests_blocked_action_into_world_state(config):
    # rm -rf / will be blocked; the blocked observation should still be recorded.
    agent = Agent(ScriptedPlanner([ToolCall("shell", {"command": "rm -rf /"})]), config=config)
    agent.run("danger")
    last = agent.world_state.last_observation()
    assert last is not None
    assert last.data.get("blocked") is True


class WorldReadingPlanner:
    """A planner that reads the world state to decide what to do.

    First it observes; then, seeing the active window in the world state, it
    acts based on what it perceived rather than a fixed script.
    """

    def __init__(self):
        self.world = None
        self.seen_window = None

    def bind_world_state(self, world: WorldState):
        self.world = world

    def next_action(self, goal, history):
        if not history:
            return ToolCall("observe", {}, reason="perceive first")
        snap = self.world.snapshot()
        win = snap.active_window
        if win is not None and self.seen_window is None:
            self.seen_window = win.title
            # React to the perceived window by writing what we saw.
            return ToolCall(
                "write_file",
                {"path": "seen.txt", "content": f"active window is {win.title}"},
                reason="react to perceived window",
            )
        return ToolCall("done", reason="acted on perception")


def test_world_reading_planner_reacts_to_perception(config):
    reg = ToolRegistry.__new__(ToolRegistry)  # build a registry with observe + file tools
    from venable.tools.files import WriteFileTool

    reg = ToolRegistry([ObserveTool(config), WriteFileTool(config)])
    guard = SafetyGuard(config, confirm=lambda *a: True)
    planner = WorldReadingPlanner()
    agent = Agent(planner, config=config, registry=reg, guard=guard)

    result = agent.run("observe then act")
    assert result.success
    # The planner was bound to the same world state the agent populated.
    assert planner.world is agent.world_state
    assert planner.seen_window == "Settings"
    assert (config.workspace / "seen.txt").read_text() == "active window is Settings"


def test_shared_world_state_between_agent_and_caller(config):
    """A caller can pass in a WorldState and observe it after the run."""
    world = WorldState()
    reg = ToolRegistry([ObserveTool(config)])
    guard = SafetyGuard(config, confirm=lambda *a: True)
    agent = Agent(ScriptedPlanner([ToolCall("observe", {})]), config=config, registry=reg, guard=guard, world_state=world)
    agent.run("observe")
    assert world.active_window().title == "Settings"
    assert world is agent.world_state
