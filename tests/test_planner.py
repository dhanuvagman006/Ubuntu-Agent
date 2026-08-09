import pytest

from venable.planner import LLMPlanner, RuleBasedPlanner, ScriptedPlanner
from venable.types import Step, ToolCall, Observation


def _hist(n):
    call = ToolCall("noop")
    obs = Observation(tool="noop", ok=True)
    return [Step(call, obs) for _ in range(n)]


def test_scripted_planner_replays_then_done():
    steps = [ToolCall("shell", {"command": "echo 1"}), ToolCall("shell", {"command": "echo 2"})]
    p = ScriptedPlanner(steps)
    assert p.next_action("g", _hist(0)).args["command"] == "echo 1"
    assert p.next_action("g", _hist(1)).args["command"] == "echo 2"
    assert p.next_action("g", _hist(2)).tool == "done"


def test_rule_based_parses_verbs():
    goal = """
    # a comment
    list .
    write out.txt :: hello world
    run echo done
    read out.txt
    """
    p = RuleBasedPlanner()
    a0 = p.next_action(goal, _hist(0))
    assert a0.tool == "list_dir" and a0.args["path"] == "."
    a1 = p.next_action(goal, _hist(1))
    assert a1.tool == "write_file"
    assert a1.args["path"] == "out.txt"
    assert a1.args["content"] == "hello world"
    a2 = p.next_action(goal, _hist(2))
    assert a2.tool == "shell" and a2.args["command"] == "echo done"
    a3 = p.next_action(goal, _hist(3))
    assert a3.tool == "read_file"
    a4 = p.next_action(goal, _hist(4))
    assert a4.tool == "done"


def test_rule_based_write_requires_separator():
    p = RuleBasedPlanner()
    with pytest.raises(ValueError):
        p.next_action("write file.txt no separator here", _hist(0))


def test_rule_based_unknown_verb():
    p = RuleBasedPlanner()
    with pytest.raises(ValueError):
        p.next_action("teleport somewhere", _hist(0))


def test_rule_based_input_verbs():
    goal = """
    click 100 200
    click 5 6 right
    move 300 400
    type hello world
    key enter
    hotkey ctrl,c
    wait 0
    """
    p = RuleBasedPlanner()
    a0 = p.next_action(goal, _hist(0))
    assert a0.tool == "click" and a0.args == {"x": 100, "y": 200}
    a1 = p.next_action(goal, _hist(1))
    assert a1.args["button"] == "right"
    a2 = p.next_action(goal, _hist(2))
    assert a2.tool == "move_mouse" and a2.args == {"x": 300, "y": 400}
    a3 = p.next_action(goal, _hist(3))
    assert a3.tool == "type_text" and a3.args["text"] == "hello world"
    a4 = p.next_action(goal, _hist(4))
    assert a4.tool == "press_key" and a4.args["key"] == "enter"
    a5 = p.next_action(goal, _hist(5))
    assert a5.tool == "hotkey" and a5.args["keys"] == "ctrl,c"
    a6 = p.next_action(goal, _hist(6))
    assert a6.tool == "wait" and a6.args["seconds"] == 0.0


def test_rule_based_click_needs_coords():
    p = RuleBasedPlanner()
    with pytest.raises(ValueError):
        p.next_action("click 100", _hist(0))


class _FakeBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResp:
    def __init__(self, text):
        self.content = [_FakeBlock(text)]


class _FakeMessages:
    def __init__(self, text):
        self._text = text

    def create(self, **kwargs):
        return _FakeResp(self._text)


class _FakeClient:
    def __init__(self, text):
        self.messages = _FakeMessages(text)


def test_llm_planner_parses_json_action():
    client = _FakeClient('{"tool": "shell", "args": {"command": "ls"}, "reason": "look"}')
    p = LLMPlanner(client=client)
    call = p.next_action("list files", [])
    assert call.tool == "shell"
    assert call.args["command"] == "ls"
    assert call.reason == "look"


def test_llm_planner_strips_code_fences():
    client = _FakeClient('```json\n{"tool": "done", "args": {}}\n```')
    p = LLMPlanner(client=client)
    call = p.next_action("done", [])
    assert call.tool == "done"
