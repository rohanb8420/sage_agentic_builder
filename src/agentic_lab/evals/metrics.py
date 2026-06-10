"""Evaluation metric helpers."""

from __future__ import annotations

from agentic_lab.schemas import AgentTrace, BenchmarkTask


def task_success(trace: AgentTrace, task: BenchmarkTask) -> tuple[bool, list[str]]:
    """Check expected answer substrings and runtime success."""

    notes: list[str] = []
    answer = (trace.final_answer or "").lower()
    success = trace.success is True
    for expected in task.expected_answer_contains:
        if expected.lower() not in answer:
            success = False
            notes.append(f"Missing expected answer term: {expected}")
    return success, notes


def tool_accuracy(trace: AgentTrace, task: BenchmarkTask) -> float:
    """Return fraction of expected tools that were called."""

    if not task.expected_tools:
        return 1.0
    called = {call.name for call in trace.tool_calls}
    hits = sum(1 for tool in task.expected_tools if tool in called)
    return hits / len(task.expected_tools)


def hallucination_pass(trace: AgentTrace, task: BenchmarkTask) -> bool:
    """Check forbidden terms are absent from final answer."""

    answer = (trace.final_answer or "").lower()
    return all(term.lower() not in answer for term in task.hallucination_forbidden_terms)
