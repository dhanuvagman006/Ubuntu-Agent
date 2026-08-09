import threading

import pytest

from venable.world_state import (
    ElementInfo,
    WindowInfo,
    WorldSnapshot,
    WorldState,
)
from venable.types import Observation


def test_update_partial_fields_and_revision():
    ws = WorldState()
    assert ws.revision == 0
    ws.update(active_window="Terminal")
    assert ws.revision == 1
    ws.update(screen_text="hello world")
    assert ws.revision == 2
    snap = ws.snapshot()
    assert snap.active_window == WindowInfo(title="Terminal")
    assert snap.screen_text == "hello world"


def test_window_normalization_from_dict():
    ws = WorldState()
    ws.update(active_window={"title": "VS Code", "app": "code", "bounds": (0, 0, 800, 600)})
    win = ws.active_window()
    assert win.title == "VS Code"
    assert win.app == "code"
    assert win.bounds == (0, 0, 800, 600)


def test_element_normalization_from_dict():
    ws = WorldState()
    ws.update(focused_element={"role": "button", "name": "Submit", "value": ""})
    el = ws.focused_element()
    assert el == ElementInfo(role="button", name="Submit", value="")


def test_element_from_string():
    ws = WorldState()
    ws.update(focused_element="username field")
    assert ws.focused_element() == ElementInfo(name="username field")


def test_invalid_window_type_raises():
    ws = WorldState()
    with pytest.raises(TypeError):
        ws.update(active_window=12345)


def test_record_observation_is_bounded():
    ws = WorldState(max_observations=3)
    for i in range(5):
        ws.record_observation(Observation(tool="t", ok=True, output=str(i)))
    recent = ws.recent_observations()
    assert len(recent) == 3
    assert [o.output for o in recent] == ["2", "3", "4"]  # oldest dropped


def test_recent_observations_limit_arg():
    ws = WorldState()
    for i in range(5):
        ws.record_observation(Observation(tool="t", ok=True, output=str(i)))
    assert [o.output for o in ws.recent_observations(2)] == ["3", "4"]
    assert ws.last_observation().output == "4"


def test_ingest_merges_perception_keys():
    ws = WorldState()
    obs = Observation(
        tool="observe",
        ok=True,
        data={
            "active_window": {"title": "Chrome"},
            "screen_text": "Sign in to continue",
            "focused_element": {"role": "textbox", "name": "email"},
            "accessibility": [{"role": "button", "name": "OK"}],
        },
    )
    ws.ingest_observation(obs)
    snap = ws.snapshot()
    assert snap.active_window.title == "Chrome"
    assert snap.text_contains("sign in")
    assert snap.focused_element.name == "email"
    assert snap.accessibility == ({"role": "button", "name": "OK"},)
    assert snap.last_observation is obs


def test_ingest_without_perception_keys_still_records():
    ws = WorldState()
    ws.ingest_observation(Observation(tool="shell", ok=True, output="done"))
    assert ws.last_observation().output == "done"
    assert ws.active_window() is None


def test_snapshot_is_immutable_and_isolated():
    ws = WorldState()
    ws.update(accessibility=[{"role": "button", "name": "A"}])
    snap = ws.snapshot()
    # Frozen dataclass: cannot reassign fields.
    with pytest.raises(Exception):
        snap.screen_text = "x"  # type: ignore[misc]
    # Mutating the store afterwards does not change the earlier snapshot.
    ws.update(screen_text="changed")
    assert snap.screen_text == ""


def test_clear_resets_state():
    ws = WorldState()
    ws.update(active_window="X", screen_text="y")
    ws.record_observation(Observation(tool="t", ok=True))
    ws.clear()
    snap = ws.snapshot()
    assert snap.active_window is None
    assert snap.screen_text == ""
    assert snap.recent_observations == ()


def test_listeners_notified_with_snapshot():
    ws = WorldState()
    seen = []
    ws.subscribe(lambda s: seen.append(s.revision))
    ws.update(screen_text="a")
    ws.update(screen_text="b")
    assert seen == [1, 2]


def test_bad_listener_does_not_break_updates():
    ws = WorldState()
    ws.subscribe(lambda s: (_ for _ in ()).throw(RuntimeError("boom")))
    # Should not raise despite the failing listener.
    ws.update(screen_text="ok")
    assert ws.screen_text() == "ok"


def test_thread_safety_concurrent_updates():
    ws = WorldState(max_observations=10000)
    n_threads = 8
    per_thread = 500

    def worker(tid):
        for i in range(per_thread):
            ws.update(screen_text=f"{tid}-{i}")
            ws.record_observation(Observation(tool="t", ok=True, output=f"{tid}-{i}"))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_ops = n_threads * per_thread * 2  # update + record per iteration
    assert ws.revision == total_ops
    assert len(ws.recent_observations()) == n_threads * per_thread
    # Snapshot must be internally consistent (no torn reads / exceptions).
    snap = ws.snapshot()
    assert isinstance(snap, WorldSnapshot)
