"""Tool-use evaluation helpers for trajectory analysis."""

from __future__ import annotations

from collections import Counter

from agentic_lab.schemas import AgentTrace


def summarize_tool_use(traces: list[AgentTrace]) -> dict[str, object]:
    """Summarize tool call and error frequency."""

    calls = Counter(call.name for trace in traces for call in trace.tool_calls)
    errors = Counter(obs.tool_name for trace in traces for obs in trace.observations if not obs.ok)
    return {
        "tool_calls": dict(calls),
        "tool_errors": dict(errors),
        "total_traces": len(traces),
    }
