from venable.tools.perception import FindOnScreenTool


def make_locator(result):
    """Return a locator callable that always yields `result`."""
    calls = []

    def locator(kind, target):
        calls.append((kind, target))
        return result

    locator.calls = calls
    return locator


def test_find_returns_coordinates(config):
    loc = make_locator((640, 480, 0.92))
    tool = FindOnScreenTool(config, locator=loc)
    obs = tool.execute({"target": "Submit", "kind": "text"})
    assert obs.ok
    assert obs.data["found"] is True
    assert obs.data["x"] == 640
    assert obs.data["y"] == 480
    assert abs(obs.data["confidence"] - 0.92) < 1e-9
    assert loc.calls == [("text", "Submit")]


def test_find_not_found(config):
    tool = FindOnScreenTool(config, locator=make_locator(None))
    obs = tool.execute({"target": "Nope", "kind": "text"})
    assert not obs.ok
    assert obs.data["found"] is False
    assert "not found" in obs.error


def test_find_image_kind(config):
    loc = make_locator((10, 20, 0.8))
    tool = FindOnScreenTool(config, locator=loc)
    obs = tool.execute({"target": "button.png", "kind": "image"})
    assert obs.ok
    assert loc.calls == [("image", "button.png")]


def test_find_empty_target(config):
    tool = FindOnScreenTool(config, locator=make_locator((1, 1, 1.0)))
    obs = tool.execute({"target": "  ", "kind": "text"})
    assert not obs.ok
    assert "empty target" in obs.error


def test_find_invalid_kind(config):
    tool = FindOnScreenTool(config, locator=make_locator((1, 1, 1.0)))
    obs = tool.execute({"target": "x", "kind": "sound"})
    assert not obs.ok
    assert "invalid kind" in obs.error


def test_find_headless_unavailable(config):
    tool = FindOnScreenTool(config, locator=None)
    if not tool.available:
        obs = tool.execute({"target": "x"})
        assert not obs.ok
        assert "headless" in obs.error
        assert obs.data["found"] is False
