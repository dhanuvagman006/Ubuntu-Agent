from venable.config import Config
from venable.safety import SafetyGuard
from venable.types import Risk, ToolCall


def test_read_is_safe(config):
    guard = SafetyGuard(config)
    v = guard.evaluate(ToolCall("read_file", {"path": "a.txt"}))
    assert v.allowed
    assert v.risk is Risk.SAFE


def test_shell_is_medium(config):
    guard = SafetyGuard(config)  # config fixture has confirmation off
    v = guard.evaluate(ToolCall("shell", {"command": "echo hi"}))
    assert v.allowed
    assert v.risk is Risk.MEDIUM


def test_shell_rm_is_high(config):
    guard = SafetyGuard(config)
    assert guard.classify(ToolCall("shell", {"command": "rm foo"})) is Risk.HIGH


def test_blocked_pattern_rm_rf_root(config):
    guard = SafetyGuard(config)
    v = guard.evaluate(ToolCall("shell", {"command": "rm -rf /"}))
    assert not v.allowed
    assert "blocked pattern" in v.reason


def test_fork_bomb_blocked(config):
    guard = SafetyGuard(config)
    v = guard.evaluate(ToolCall("shell", {"command": ":(){ :|:& };:"}))
    assert not v.allowed


def test_confirmation_required_and_denied():
    cfg = Config(require_confirmation=True)
    guard = SafetyGuard(cfg)  # default confirm denies
    v = guard.evaluate(ToolCall("shell", {"command": "echo hi"}))
    assert not v.allowed
    assert "not approved" in v.reason


def test_confirmation_approved_via_callback():
    cfg = Config(require_confirmation=True)
    guard = SafetyGuard(cfg, confirm=lambda call, risk, reason: True)
    v = guard.evaluate(ToolCall("shell", {"command": "echo hi"}))
    assert v.allowed


def test_path_escape_blocked_by_guard(config):
    guard = SafetyGuard(config)
    v = guard.evaluate(ToolCall("write_file", {"path": "/etc/passwd", "content": "x"}))
    assert not v.allowed
    assert "escapes workspace" in v.reason
