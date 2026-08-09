"""Configuration for Venable.

Values come from defaults, overridable by environment variables prefixed with
``VENABLE_``. The workspace root is the sandbox that file/shell tools are
confined to.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Command fragments that are never allowed, even with confirmation.
DEFAULT_BLOCKED_PATTERNS: List[str] = [
    r"rm\s+-rf\s+/",       # nuke the filesystem root
    r":\(\)\s*\{.*\};:",   # fork bomb
    r"mkfs",                # format a disk
    r"dd\s+if=.*of=/dev/",  # raw device write
    r">\s*/dev/sd",         # clobber a block device
    r"chmod\s+-R\s+777\s+/",
    r"shutdown",
    r"reboot",
]


@dataclass
class RetryPolicy:
    """Controls automatic re-execution of failed actions.

    ``max_retries`` is the number of *additional* attempts after the first.
    Retries apply only to tools named in ``tools`` unless ``all_tools`` is set.
    Backoff is linear: attempt *n* waits ``backoff_s * n`` seconds.
    """

    max_retries: int = 0
    backoff_s: float = 0.0
    tools: tuple = ()
    all_tools: bool = False

    def applies_to(self, tool: str) -> bool:
        if self.max_retries <= 0:
            return False
        return self.all_tools or tool in self.tools


@dataclass
class Config:
    workspace: Path = field(
        default_factory=lambda: Path(
            os.environ.get("VENABLE_WORKSPACE", os.getcwd())
        ).resolve()
    )
    max_steps: int = field(default_factory=lambda: _env_int("VENABLE_MAX_STEPS", 25))
    # If True, MEDIUM/HIGH risk actions require confirmation callback approval.
    require_confirmation: bool = field(
        default_factory=lambda: _env_bool("VENABLE_REQUIRE_CONFIRMATION", True)
    )
    # In dry_run mode nothing with side effects actually executes.
    dry_run: bool = field(default_factory=lambda: _env_bool("VENABLE_DRY_RUN", False))
    shell_timeout_s: int = field(
        default_factory=lambda: _env_int("VENABLE_SHELL_TIMEOUT", 30)
    )
    blocked_patterns: List[str] = field(
        default_factory=lambda: list(DEFAULT_BLOCKED_PATTERNS)
    )
    retry: "RetryPolicy" = field(
        default_factory=lambda: RetryPolicy(
            max_retries=_env_int("VENABLE_MAX_RETRIES", 0),
            all_tools=_env_bool("VENABLE_RETRY_ALL", False),
        )
    )

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def contains(self, path: Path) -> bool:
        """True if ``path`` resolves to somewhere inside the workspace."""
        try:
            Path(path).resolve().relative_to(self.workspace)
            return True
        except ValueError:
            return False
