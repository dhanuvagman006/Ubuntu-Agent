from venable.audit import AuditLog
from venable.agent import Agent
from venable.planner import ScriptedPlanner
from venable.safety import Verdict
from venable.types import Observation, Risk, ToolCall


def test_audit_writes_jsonl(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    call = ToolCall("shell", {"command": "echo hi"}, reason="test")
    verdict = Verdict(allowed=True, risk=Risk.MEDIUM)
    obs = Observation(tool="shell", ok=True, output="hi", duration_s=0.01)
    log.record(1, call, verdict, obs)

    entries = log.entries()
    assert len(entries) == 1
    e = entries[0]
    assert e["tool"] == "shell"
    assert e["args"]["command"] == "echo hi"
    assert e["verdict"]["risk"] == "medium"
    assert e["decision"] == "allowed"
    assert e["observation"]["ok"] is True
    assert e["observation"]["output"] == "hi"


def test_audit_records_denied_decision(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.record(1, ToolCall("shell", {"command": "rm -rf /"}), Verdict(allowed=False, risk=Risk.HIGH, reason="blocked"), None)
    e = log.entries()[0]
    assert e["decision"] == "denied"
    assert e["verdict"]["allowed"] is False


def test_audit_in_memory_mode():
    log = AuditLog()  # no path -> in-memory
    assert log.path is None
    log.record(1, ToolCall("wait", {"seconds": 0}), None, None)
    log.record(2, ToolCall("wait", {"seconds": 0}), None, None)
    assert log.count == 2
    assert len(log.entries()) == 2


def test_audit_is_append_only(tmp_path):
    p = tmp_path / "log.jsonl"
    log = AuditLog(p)
    log.record(1, ToolCall("a", {}), None, None)
    first = p.read_text()
    log.record(2, ToolCall("b", {}), None, None)
    second = p.read_text()
    # The second write must extend the first, never rewrite it.
    assert second.startswith(first)
    assert second.count("\n") == 2


def test_audit_count(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(3):
        log.record(i, ToolCall("wait", {"seconds": 0}), None, None)
    assert log.count == 3
    assert len(log.entries()) == 3


def test_audit_truncates_long_output(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    big = "x" * 5000
    log.record(1, ToolCall("shell", {}), None, Observation(tool="shell", ok=True, output=big))
    entry = log.entries()[0]
    assert "chars]" in entry["observation"]["output"]
    assert len(entry["observation"]["output"]) < 5000


def test_audit_handles_nonjson_args(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.record(1, ToolCall("x", {"obj": object()}), None, None)
    entry = log.entries()[0]
    assert isinstance(entry["args"], str)  # coerced to string


def test_agent_writes_audit_for_every_step(config, tmp_path):
    log = AuditLog(tmp_path / "run.jsonl")
    steps = [
        ToolCall("write_file", {"path": "a.txt", "content": "x"}),
        ToolCall("shell", {"command": "rm -rf /"}),  # will be blocked
    ]
    agent = Agent(ScriptedPlanner(steps), config=config, audit=log)
    agent.run("mixed")
    entries = log.entries()
    assert len(entries) == 2
    assert entries[0]["observation"]["ok"] is True
    assert entries[1]["verdict"]["allowed"] is False
    assert entries[1]["observation"]["ok"] is False


def test_agent_has_default_in_memory_audit(config):
    # No audit passed: agent still records every action in memory.
    steps = [ToolCall("write_file", {"path": "a.txt", "content": "x"})]
    agent = Agent(ScriptedPlanner(steps), config=config)
    agent.run("one step")
    assert agent.audit is not None
    assert agent.audit.path is None  # in-memory
    entries = agent.audit.entries()
    assert len(entries) == 1
    assert entries[0]["tool"] == "write_file"
    assert entries[0]["decision"] == "allowed"
