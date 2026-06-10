"""Lightweight task graph and human checkpoint primitives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraphState:
    """Mutable state carried through the task graph."""

    values: dict[str, Any] = field(default_factory=dict)
    checkpoints: list[str] = field(default_factory=list)


GraphNode = Callable[[GraphState], GraphState]


class TaskStateGraph:
    """Small sequential graph executor for transparent educational runs."""

    def __init__(self) -> None:
        self._nodes: list[tuple[str, GraphNode]] = []

    def add_node(self, name: str, node: GraphNode) -> None:
        """Append a node to the graph."""

        self._nodes.append((name, node))

    def run(self, state: GraphState) -> GraphState:
        """Run nodes in insertion order."""

        for name, node in self._nodes:
            state.values["current_node"] = name
            state = node(state)
        return state


class HumanCheckpointRequiredError(Exception):
    """Raised when a run pauses for human review."""

    def __init__(self, checkpoint_id: str) -> None:
        self.checkpoint_id = checkpoint_id
        super().__init__(f"Human checkpoint required: {checkpoint_id}")
