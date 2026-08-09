import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from venable.config import Config  # noqa: E402


@pytest.fixture
def config(tmp_path):
    """A Config sandboxed to a temp workspace, no confirmation friction."""
    return Config(workspace=tmp_path, require_confirmation=False, max_steps=20)
