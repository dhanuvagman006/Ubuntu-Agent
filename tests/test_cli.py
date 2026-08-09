import json

from venable.cli import main, render, build_parser
from venable.types import AgentResult, Step, ToolCall, Observation


def test_cli_runs_inline_goal(tmp_path, capsys):
    rc = main(["--yes", "--workspace", str(tmp_path), "write out.txt :: hi\nread out.txt"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SUCCESS" in out
    assert (tmp_path / "out.txt").read_text() == "hi"


def test_cli_no_goal_errors(capsys):
    rc = main([])
    err = capsys.readouterr().err
    assert rc == 2
    assert "provide a goal" in err


def test_cli_reads_goal_from_file(tmp_path, capsys):
    goal_file = tmp_path / "goal.txt"
    goal_file.write_text("run echo fromfile")
    rc = main(["--yes", "--workspace", str(tmp_path), "--file", str(goal_file)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "fromfile" in out


def test_cli_blocked_action_returns_nonzero(tmp_path, capsys):
    rc = main(["--yes", "--workspace", str(tmp_path), "run rm -rf /"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "INCOMPLETE" in out


def test_cli_dry_run(tmp_path, capsys):
    rc = main(["--yes", "--dry-run", "--workspace", str(tmp_path), "run touch made.txt"])
    capsys.readouterr()
    assert rc == 0
    assert not (tmp_path / "made.txt").exists()


def test_cli_writes_audit_log(tmp_path, capsys):
    audit_path = tmp_path / "audit.jsonl"
    rc = main([
        "--yes",
        "--workspace", str(tmp_path),
        "--audit", str(audit_path),
        "run echo hello",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert audit_path.exists()
    assert "Audit log:" in out
    lines = [json.loads(l) for l in audit_path.read_text().splitlines() if l.strip()]
    assert lines[0]["tool"] == "shell"


def test_render_formats_steps():
    result = AgentResult(goal="do stuff", success=True, message="done")
    result.steps.append(
        Step(ToolCall("shell", {"command": "echo x"}), Observation(tool="shell", ok=True, output="x"))
    )
    text = render(result)
    assert "SUCCESS" in text
    assert "shell" in text


def test_parser_defaults():
    args = build_parser().parse_args(["hello"])
    assert args.goal == "hello"
    assert args.planner == "rule"
    assert args.yes is False
