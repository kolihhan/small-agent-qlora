"""Opt-in FreeHand-inspired treatments, preserving the original tool boundary."""
from __future__ import annotations

import json
from pathlib import Path

from ..tools.base import Tool, ToolResult

HARNESS_MODES = ("baseline", "minimal", "gateway", "minimal-gateway", "minimal-gateway-memory")
MINIMAL_PROMPT = "You are an assistant. The runtime provides tools and returns their observations. You may use them or respond directly to the user."


class CommandGateway(Tool):
    """One model-facing command interface; never executes a shell."""

    name = "command"

    def __init__(self, tools: dict[str, Tool]):
        self.tools = tools
        self.description = "Dispatch one operation with its JSON arguments. Operations:\n" + "\n".join(
            f"{name}: {tool.description} {json.dumps(tool.schema, separators=(',', ':'))}"
            for name, tool in tools.items()
        )
        self.schema = {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": list(tools)},
                "arguments": {"type": "object"},
            },
            "required": ["operation", "arguments"],
            "additionalProperties": False,
        }

    def validate_arguments(self, arguments: dict) -> str | None:
        error = super().validate_arguments(arguments)
        if error is not None:
            return error
        return self.tools[arguments["operation"]].validate_arguments(arguments["arguments"])

    def run(self, arguments: dict, workspace: Path) -> ToolResult:
        error = self.validate_arguments(arguments)
        if error is not None:
            return ToolResult(False, error, "BAD_ARGUMENTS")
        return self.tools[arguments["operation"]].run(arguments["arguments"], workspace)


class CompactContext(Tool):
    name = "compact_context"
    description = "Replace earlier tool turns with your own concise memory. The task and current tool turn remain."
    schema = {
        "type": "object",
        "properties": {"memory": {"type": "string", "minLength": 1, "maxLength": 1500}},
        "required": ["memory"], "additionalProperties": False,
    }

    def __init__(self):
        self.requested = False

    def run(self, arguments: dict, workspace: Path) -> ToolResult:
        self.requested = True
        return ToolResult(True, "Model-selected memory: " + arguments["memory"])


def model_tools(tools: dict[str, Tool], harness: str) -> dict[str, Tool]:
    if harness not in HARNESS_MODES:
        raise ValueError(f"unknown harness: {harness}")
    if harness in ("gateway", "minimal-gateway", "minimal-gateway-memory"):
        return {"command": CommandGateway(tools)}
    return tools
