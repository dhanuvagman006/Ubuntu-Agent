import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from venable.config import Config  # noqa: E402
from venable import killswitch as _killswitch  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_global_killswitch():
    """Ensure the process-global kill switch never leaks between tests."""
    _killswitch.reset()
    yield
    _killswitch.reset()


@pytest.fixture
def config(tmp_path):
    """A Config sandboxed to a temp workspace, no confirmation friction."""
    return Config(workspace=tmp_path, require_confirmation=False, max_steps=20)
