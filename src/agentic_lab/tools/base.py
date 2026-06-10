"""Typed tool abstractions used by executor agents."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from agentic_lab.schemas import ToolObservation

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class ToolError(Exception):
    """Recoverable tool execution error."""


class Tool(ABC, Generic[InputT, OutputT]):
    """Base class for all typed tools."""

    name: str
    description: str
    input_model: type[InputT]
    output_model: type[OutputT]

    @abstractmethod
    def run(self, args: InputT) -> OutputT:
        """Execute the tool and return typed output."""

    def invoke(self, call_id: str, arguments: dict[str, object]) -> ToolObservation:
        """Validate arguments, run the tool, and normalize errors."""

        started = time.perf_counter()
        try:
            args = self.input_model.model_validate(arguments)
            output = self.run(args)
            return ToolObservation(
                call_id=call_id,
                tool_name=self.name,
                ok=True,
                output=output.model_dump(),
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except (ToolError, ValidationError, OSError, ValueError) as exc:
            return ToolObservation(
                call_id=call_id,
                tool_name=self.name,
                ok=False,
                error=str(exc),
                latency_ms=(time.perf_counter() - started) * 1000,
            )


class ToolRegistry:
    """Registry for named tools available to an executor."""

    def __init__(self, tools: list[Tool[Any, Any]] | None = None) -> None:
        self._tools: dict[str, Tool[Any, Any]] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool[Any, Any]) -> None:
        """Register a tool by name."""

        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any, Any]:
        """Return a registered tool or raise a recoverable tool error."""

        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolError(f"Unknown tool: {name}") from exc

    def list_tools(self) -> list[Tool[Any, Any]]:
        """Return tools sorted by name for stable prompts and docs."""

        return [self._tools[name] for name in sorted(self._tools)]
