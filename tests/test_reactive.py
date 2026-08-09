from venable.agent import Agent
from venable.planner import ReactivePlanner
from venable.safety import SafetyGuard
from venable.tools.base import ToolRegistry
from venable.tools.input import ClickTool
from venable.tools.perception import FindOnScreenTool, ScreenshotTool
from venable.types import Observation, Step, ToolCall


def _hist(*pairs):
    """Build history from (ToolCall, Observation) pairs."""
    return [Step(c, o) for c, o in pairs]


def test_reactive_starts_with_screenshot():
    p = ReactivePlanner()
    action = p.next_action("Login", [])
    assert action.tool == "screenshot"


def test_reactive_screenshot_then_find():
    p = ReactivePlanner()
    hist = _hist((ToolCall("screenshot", {}), Observation(tool="screenshot", ok=True)))
    action = p.next_action("Login", hist)
    assert action.tool == "find_on_screen"
    assert action.args["target"] == "Login"
    assert action.args["kind"] == "text"


def test_reactive_image_target_prefix():
    p = ReactivePlanner()
    hist = _hist((ToolCall("screenshot", {}), Observation(tool="screenshot", ok=True)))
    action = p.next_action("image:ok_button.png", hist)
    assert action.args["kind"] == "image"
    assert action.args["target"] == "ok_button.png"


def test_reactive_found_then_click():
    p = ReactivePlanner()
    found = Observation(tool="find_on_screen", ok=True, data={"found": True, "x": 100, "y": 200})
    hist = _hist(
        (ToolCall("screenshot", {}), Observation(tool="screenshot", ok=True)),
        (ToolCall("find_on_screen", {}), found),
    )
    action = p.next_action("Login", hist)
    assert action.tool == "click"
    assert action.args == {"x": 100, "y": 200}


def test_reactive_click_then_done():
    p = ReactivePlanner()
    hist = _hist(
        (ToolCall("screenshot", {}), Observation(tool="screenshot", ok=True)),
        (ToolCall("find_on_screen", {}), Observation(tool="find_on_screen", ok=True, data={"found": True, "x": 1, "y": 2})),
        (ToolCall("click", {}), Observation(tool="click", ok=True)),
    )
    action = p.next_action("Login", hist)
    assert action.tool == "done"


def test_reactive_retries_when_not_found():
    p = ReactivePlanner(max_attempts=3)
    not_found = Observation(tool="find_on_screen", ok=False, data={"found": False})
    hist = _hist(
        (ToolCall("screenshot", {}), Observation(tool="screenshot", ok=True)),
        (ToolCall("find_on_screen", {}), not_found),
    )
    action = p.next_action("Login", hist)
    assert action.tool == "screenshot"  # retry: re-perceive


def test_reactive_gives_up_after_max_attempts():
    p = ReactivePlanner(max_attempts=2)
    nf = Observation(tool="find_on_screen", ok=False, data={"found": False})
    hist = _hist(
        (ToolCall("screenshot", {}), Observation(tool="screenshot", ok=True)),
        (ToolCall("find_on_screen", {}), nf),
        (ToolCall("screenshot", {}), Observation(tool="screenshot", ok=True)),
        (ToolCall("find_on_screen", {}), nf),
    )
    action = p.next_action("Login", hist)
    assert action.tool == "done"
    assert "not found" in action.reason


def test_reactive_full_loop_with_agent(config):
    """End-to-end: screenshot -> find -> click, all via injected backends."""
    # Screenshot backend writes a dummy file and reports a size.
    def screenshot_backend(path):
        from pathlib import Path
        Path(path).write_bytes(b"PNG")
        return (1280, 720)

    # Locator finds the target at a fixed spot.
    def locator(kind, target):
        return (500, 350, 0.95)

    # Click backend records the click.
    clicks = []

    class ClickBackend:
        def move(self, x, y): ...
        def click(self, x, y, button): clicks.append((x, y, button))
        def type_text(self, t): ...
        def press_key(self, k): ...
        def hotkey(self, *k): ...

    reg = ToolRegistry([
        ScreenshotTool(config, backend=screenshot_backend),
        FindOnScreenTool(config, locator=locator),
        ClickTool(config, backend=ClickBackend()),
    ])
    guard = SafetyGuard(config, confirm=lambda c, r, x: True)
    agent = Agent(ReactivePlanner(), config=config, registry=reg, guard=guard)

    result = agent.run("Login")
    assert result.success
    tools_used = [s.call.tool for s in result.steps]
    assert tools_used == ["screenshot", "find_on_screen", "click"]
    assert clicks == [(500, 350, "left")]
