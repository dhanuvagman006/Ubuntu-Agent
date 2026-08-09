"""Shell execution tool."""
from __future__ import annotations

import subprocess
from typing import Any

from ..types import Observation
from .base import Tool


class ShellTool(Tool):
    name = "shell"
    description = "Run a shell command inside the workspace and capture output."

    def run(self, command: str = "", **_: Any) -> Observation:
        command = str(command).strip()
        if not command:
            return Observation(tool=self.name, ok=False, error="empty command")

        if self.config.dry_run:
            return Observation(
                tool=self.name,
                ok=True,
                output=f"[dry-run] would execute: {command}",
                data={"dry_run": True},
            )

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.config.workspace),
                capture_output=True,
                text=True,
                timeout=self.config.shell_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return Observation(
                tool=self.name,
                ok=False,
                error=f"timed out after {self.config.shell_timeout_s}s",
            )

        combined = proc.stdout
        if proc.stderr:
            combined = (combined + "\n" + proc.stderr).strip()
        return Observation(
            tool=self.name,
            ok=(proc.returncode == 0),
            output=combined,
            error="" if proc.returncode == 0 else f"exit code {proc.returncode}",
            data={"returncode": proc.returncode},
        )
