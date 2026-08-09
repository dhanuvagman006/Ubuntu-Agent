from venable.tools.input import (
    ClickTool,
    HotkeyTool,
    MoveMouseTool,
    PressKeyTool,
    TypeTextTool,
    WaitTool,
)


class RecordingBackend:
    """Records input calls instead of touching a real display."""

    def __init__(self):
        self.calls = []

    def move(self, x, y):
        self.calls.append(("move", x, y))

    def click(self, x, y, button):
        self.calls.append(("click", x, y, button))

    def type_text(self, text):
        self.calls.append(("type", text))

    def press_key(self, key):
        self.calls.append(("key", key))

    def hotkey(self, *keys):
        self.calls.append(("hotkey", keys))


def test_click_records(config):
    be = RecordingBackend()
    obs = ClickTool(config, backend=be).execute({"x": 10, "y": 20})
    assert obs.ok
    assert be.calls == [("click", 10, 20, "left")]


def test_click_invalid_button(config):
    be = RecordingBackend()
    obs = ClickTool(config, backend=be).execute({"x": 1, "y": 2, "button": "purple"})
    assert not obs.ok
    assert "invalid button" in obs.error


def test_move_mouse_records(config):
    be = RecordingBackend()
    obs = MoveMouseTool(config, backend=be).execute({"x": 5, "y": 6})
    assert obs.ok
    assert be.calls == [("move", 5, 6)]


def test_type_text_records(config):
    be = RecordingBackend()
    obs = TypeTextTool(config, backend=be).execute({"text": "hello"})
    assert obs.ok
    assert be.calls == [("type", "hello")]
    assert obs.data["length"] == 5


def test_press_key_records(config):
    be = RecordingBackend()
    obs = PressKeyTool(config, backend=be).execute({"key": "enter"})
    assert obs.ok
    assert be.calls == [("key", "enter")]


def test_press_key_empty(config):
    be = RecordingBackend()
    obs = PressKeyTool(config, backend=be).execute({"key": "  "})
    assert not obs.ok


def test_hotkey_from_string(config):
    be = RecordingBackend()
    obs = HotkeyTool(config, backend=be).execute({"keys": "ctrl,c"})
    assert obs.ok
    assert be.calls == [("hotkey", ("ctrl", "c"))]


def test_hotkey_from_list(config):
    be = RecordingBackend()
    obs = HotkeyTool(config, backend=be).execute({"keys": ["ctrl", "shift", "t"]})
    assert obs.ok
    assert be.calls == [("hotkey", ("ctrl", "shift", "t"))]


def test_hotkey_empty(config):
    be = RecordingBackend()
    obs = HotkeyTool(config, backend=be).execute({"keys": ""})
    assert not obs.ok


def test_input_headless_unavailable(config):
    obs = ClickTool(config, backend=None).execute({"x": 1, "y": 1})
    if not ClickTool(config, backend=None).available:
        assert not obs.ok
        assert "headless" in obs.error


def test_dry_run_does_not_call_backend(config):
    config.dry_run = True
    be = RecordingBackend()
    obs = ClickTool(config, backend=be).execute({"x": 1, "y": 2})
    assert obs.ok
    assert be.calls == []
    assert "dry-run" in obs.output


def test_wait_clamps_and_runs(config):
    obs = WaitTool(config).execute({"seconds": 0})
    assert obs.ok
    assert obs.data["seconds"] == 0.0


def test_wait_invalid(config):
    obs = WaitTool(config).execute({"seconds": "soon"})
    assert not obs.ok


def test_wait_dry_run_skips_sleep(config):
    config.dry_run = True
    obs = WaitTool(config).execute({"seconds": 99})  # would clamp to 30, but dry-run skips
    assert obs.ok
    assert obs.data["seconds"] == 30.0
