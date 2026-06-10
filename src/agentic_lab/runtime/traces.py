"""Trace persistence for API inspection and training exports."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_lab.schemas import AgentTrace


class TraceStore:
    """File-backed JSON trace store."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, trace: AgentTrace) -> Path:
        """Persist a trace as pretty JSON."""

        path = self.root / f"{trace.trace_id}.json"
        path.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
        return path

    def get(self, trace_id: str) -> AgentTrace | None:
        """Load a trace by id."""

        path = self.root / f"{trace_id}.json"
        if not path.exists():
            return None
        return AgentTrace.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[AgentTrace]:
        """Load all traces sorted by creation time."""

        traces = [
            AgentTrace.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(self.root.glob("*.json"))
        ]
        return sorted(traces, key=lambda trace: trace.created_at)

    def export_jsonl(self, output_path: Path) -> Path:
        """Export all traces to JSONL."""

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            for trace in self.list():
                file.write(json.dumps(trace.model_dump(mode="json")) + "\n")
        return output_path
