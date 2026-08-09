from pathlib import Path

from venable.tools import default_registry
from venable.tools.files import ReadFileTool, WriteFileTool, ListDirTool, DeleteFileTool
from venable.tools.shell import ShellTool
from venable.tools.perception import ScreenshotTool


def test_write_then_read_roundtrip(config):
    WriteFileTool(config).execute({"path": "notes/a.txt", "content": "hello"})
    obs = ReadFileTool(config).execute({"path": "notes/a.txt"})
    assert obs.ok
    assert obs.output == "hello"


def test_read_missing_file(config):
    obs = ReadFileTool(config).execute({"path": "nope.txt"})
    assert not obs.ok
    assert "no such file" in obs.error


def test_list_dir(config):
    WriteFileTool(config).execute({"path": "x.txt", "content": "1"})
    WriteFileTool(config).execute({"path": "sub/y.txt", "content": "2"})
    obs = ListDirTool(config).execute({"path": "."})
    assert obs.ok
    assert "x.txt" in obs.output
    assert "sub/" in obs.output


def test_delete_file(config):
    WriteFileTool(config).execute({"path": "gone.txt", "content": "x"})
    obs = DeleteFileTool(config).execute({"path": "gone.txt"})
    assert obs.ok
    assert not (config.workspace / "gone.txt").exists()


def test_path_escape_blocked(config):
    obs = WriteFileTool(config).execute({"path": "../escape.txt", "content": "x"})
    assert not obs.ok
    assert "outside workspace" in obs.error


def test_shell_runs_command(config):
    obs = ShellTool(config).execute({"command": "echo venable"})
    assert obs.ok
    assert "venable" in obs.output
    assert obs.data["returncode"] == 0


def test_shell_nonzero_exit(config):
    obs = ShellTool(config).execute({"command": "exit 3"})
    assert not obs.ok
    assert obs.data["returncode"] == 3


def test_shell_empty_command(config):
    obs = ShellTool(config).execute({"command": "   "})
    assert not obs.ok


def test_shell_dry_run(config):
    config.dry_run = True
    obs = ShellTool(config).execute({"command": "echo hi"})
    assert obs.ok
    assert obs.data.get("dry_run")
    assert "would execute" in obs.output


def test_screenshot_headless_stub(config):
    tool = ScreenshotTool(config, backend=None)
    if not tool.available:
        obs = tool.execute({})
        assert not obs.ok
        assert "headless" in obs.error


def test_screenshot_with_injected_backend(config):
    def fake_backend(save_path: str):
        Path(save_path).write_bytes(b"PNG")
        return (1920, 1080)

    tool = ScreenshotTool(config, backend=fake_backend)
    obs = tool.execute({"path": "shot.png"})
    assert obs.ok
    assert obs.data["width"] == 1920
    assert (config.workspace / "shot.png").exists()


def test_registry_has_all_tools(config):
    reg = default_registry(config)
    for name in ["shell", "read_file", "write_file", "list_dir", "delete_file", "screenshot"]:
        assert name in reg


def test_tool_execute_catches_bad_args(config):
    obs = WriteFileTool(config).execute({"totally": "wrong"})
    # Missing required content defaults to "", path "" -> resolves to workspace dir.
    # Writing to a directory path should fail gracefully, not crash.
    assert obs.tool == "write_file"
