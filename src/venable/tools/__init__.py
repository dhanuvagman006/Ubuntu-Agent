"""Venable tools."""
from __future__ import annotations

from ..config import Config
from .base import Tool, ToolRegistry
from .files import DeleteFileTool, ListDirTool, ReadFileTool, WriteFileTool
from .input import (
    ClickTool,
    HotkeyTool,
    MoveMouseTool,
    PressKeyTool,
    TypeTextTool,
    WaitTool,
)
from .perception import FindOnScreenTool, ScreenshotTool
from .shell import ShellTool

__all__ = [
    "Tool",
    "ToolRegistry",
    "ShellTool",
    "ReadFileTool",
    "WriteFileTool",
    "ListDirTool",
    "DeleteFileTool",
    "ScreenshotTool",
    "FindOnScreenTool",
    "ClickTool",
    "MoveMouseTool",
    "TypeTextTool",
    "PressKeyTool",
    "HotkeyTool",
    "WaitTool",
    "default_registry",
]


def default_registry(config: Config) -> ToolRegistry:
    """Build the standard set of tools for an operating agent."""
    return ToolRegistry(
        [
            ShellTool(config),
            ReadFileTool(config),
            WriteFileTool(config),
            ListDirTool(config),
            DeleteFileTool(config),
            ScreenshotTool(config),
            FindOnScreenTool(config),
            ClickTool(config),
            MoveMouseTool(config),
            TypeTextTool(config),
            PressKeyTool(config),
            HotkeyTool(config),
            WaitTool(config),
        ]
    )
