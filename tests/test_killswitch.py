import os
import signal
import time

import pytest

from venable import killswitch
from venable.killswitch import KillSwitch, KillSwitchEngaged, default_switch
from venable.agent import Agent
from venable.config import Config
from venable.planner import ScriptedPlanner
from venable.safety import SafetyGuard
from venable.tools.base import Tool, ToolRegistry
from venable.types import Observation, ToolCall


# --- unit: the switch itself ---------------------------------------------
def test_trip_and_reset():
    ks = KillSwitch()
    assert not ks.is_engaged()
    ks.trip("boom")
    assert ks.is_engaged()
    assert ks.reason == "boom"
    assert ks.engaged_at is not None
    ks.reset()
    assert not ks.is_engaged()
    assert ks.reason == ""


def test_trip_is_idempotent_keeps_first_reason():
    ks = KillSwitch()
    ks.trip("first")
    ks.trip("second")
    assert ks.reason == "first"


def test_bool_protocol():
    ks = KillSwitch()
    assert not bool(ks)
    ks.trip()
    assert bool(ks)


def test_listener_notified_once():
    ks = KillSwitch()
    seen = []
    ks.subscribe(lambda reason: seen.append(reason))
    ks.trip("stop now")
    ks.trip("again")  # idempotent, no second notification
    assert seen == ["stop now"]


def test_bad_listener_does_not_prevent_trip():
    ks = KillSwitch()
    ks.subscribe(lambda r: (_ for _ in ()).throw(RuntimeError("x")))
    ks.trip("still works")
    assert ks.is_engaged()


def test_raise_if_engaged():
    ks = KillSwitch()
    ks.raise_if_engaged()  # no-op when disengaged
    ks.trip("halt")
    with pytest.raises(KillSwitchEngaged) as exc:
        ks.raise_if_engaged()
    assert exc.value.reason == "halt"


def test_engage_alias():
    ks = KillSwitch()
    ks.engage("via alias")
    assert ks.is_engaged()


# --- global default switch -----------------------------------------------
def test_module_level_functions_use_singleton():
    assert not killswitch.is_engaged()
    killswitch.trip("global stop")
    assert killswitch.is_engaged()
    assert default_switch().reason == "global stop"
    killswitch.reset()
    assert not killswitch.is_engaged()


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="no SIGUSR1 on this platform")
def test_signal_handler_trips_switch():
    ks = KillSwitch()
    sig = killswitch.install_signal_handler(signal.SIGUSR1, switch=ks)
    os.kill(os.getpid(), sig)
    # Give the signal a moment to be delivered.
    for _ in range(100):
        if ks.is_engaged():
            break
        time.sleep(0.005)
    assert ks.is_engaged()


# --- enforcement at the permission chokepoint ----------------------------
def test_guard_denies_everything_when_engaged(config):
    ks = KillSwitch()
    guard = SafetyGuard(config, confirm=lambda *a: True, killswitch=ks)
    # A normally-safe read is denied once the switch is engaged.
    ks.trip("emergency")
    v = guard.evaluate(ToolCall("read_file", {"path": "a.txt"}))
    assert not v.allowed
    assert "kill switch engaged" in v.reason
    # After reset, the same action is permitted again.
    ks.reset()
    assert guard.evaluate(ToolCall("read_file", {"path": "a.txt"})).allowed


def test_guard_uses_global_switch_by_default(config):
    guard = SafetyGuard(config, confirm=lambda *a: True)
    killswitch.trip("global")
    assert not guard.evaluate(ToolCall("read_file", {"path": "a.txt"})).allowed


# --- enforcement in the agent loop ---------------------------------------
def test_agent_halts_immediately_when_engaged(config):
    ks = KillSwitch()
    ks.trip("pre-tripped")
    agent = Agent(
        ScriptedPlanner([ToolCall("write_file", {"path": "a.txt", "content": "x"})]),
        config=config,
        killswitch=ks,
    )
    result = agent.run("do work")
    assert not result.success
    assert result.num_steps == 0
    assert "kill switch" in result.message
    assert not (config.workspace / "a.txt").exists()


class TrippingTool(Tool):
    """A tool that trips the kill switch as a side effect of running."""

    name = "tripper"

    def __init__(self, config, ks):
        super().__init__(config)
        self.ks = ks

    def run(self, **args):
        self.ks.trip("tripped mid-run")
        return Observation(tool=self.name, ok=True, output="tripped")


def test_agent_halts_mid_run_after_switch_trips(config):
    ks = KillSwitch()
    reg = ToolRegistry([TrippingTool(config, ks)])
    # Add a file tool for the second step that must never execute.
    from venable.tools.files import WriteFileTool

    reg.register(WriteFileTool(config))
    guard = SafetyGuard(config, confirm=lambda *a: True, killswitch=ks)
    steps = [
        ToolCall("tripper", {}),
        ToolCall("write_file", {"path": "should_not_exist.txt", "content": "x"}),
    ]
    agent = Agent(ScriptedPlanner(steps), config=config, registry=reg, guard=guard, killswitch=ks)
    result = agent.run("trip then try to write")
    # Step 1 ran (and tripped); the loop halts before step 2.
    assert result.num_steps == 1
    assert result.steps[0].observation.output == "tripped"
    assert "kill switch" in result.message
    assert not (config.workspace / "should_not_exist.txt").exists()


def test_agent_shares_switch_with_autocreated_guard(config):
    ks = KillSwitch()
    agent = Agent(ScriptedPlanner([]), config=config, killswitch=ks)
    assert agent.guard.killswitch is ks
    assert agent.killswitch is ks


def test_agent_records_nothing_actionable_after_halt(config):
    ks = KillSwitch()
    ks.trip("stop")
    agent = Agent(ScriptedPlanner([ToolCall("shell", {"command": "echo hi"})]), config=config, killswitch=ks)
    agent.run("x")
    # Nothing executed, so the audit trail has no action records.
    assert agent.audit.count == 0
