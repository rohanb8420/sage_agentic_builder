"""Default tool registry."""

from typing import Any

from agentic_lab.tools.base import Tool, ToolRegistry
from agentic_lab.tools.calculator import CalculatorTool
from agentic_lab.tools.crm import MockCRMTool
from agentic_lab.tools.file_retrieval import FileRetrievalTool
from agentic_lab.tools.search import MockSearchTool


def default_tools() -> ToolRegistry:
    """Return the default local tool registry."""

    tools: list[Tool[Any, Any]] = [
        CalculatorTool(),
        FileRetrievalTool(),
        MockCRMTool(),
        MockSearchTool(),
    ]
    return ToolRegistry(tools)
