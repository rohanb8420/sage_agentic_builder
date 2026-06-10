"""Prompt optimization examples using trace feedback."""

from __future__ import annotations

from collections import Counter

from agentic_lab.schemas import AgentTrace


def suggest_prompt_improvements(traces: list[AgentTrace]) -> list[str]:
    """Generate lightweight prompt improvement suggestions from failures."""

    failed = [trace for trace in traces if trace.success is False]
    suggestions: list[str] = []
    failed_tools = Counter(
        observation.tool_name
        for trace in failed
        for observation in trace.observations
        if not observation.ok
    )
    if failed_tools:
        tool, _ = failed_tools.most_common(1)[0]
        suggestions.append(f"Clarify when and how to call `{tool}`; add input examples.")
    if any(
        "Missing expected answer term" in event.content
        for trace in failed
        for event in trace.events
    ):
        suggestions.append("Ask the synthesizer to explicitly include expected factual fields.")
    if not suggestions:
        suggestions.append(
            "No obvious prompt issue found; add harder eval cases before optimizing."
        )
    return suggestions
