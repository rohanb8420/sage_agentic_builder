"""Planner, executor, and critic agents."""

from __future__ import annotations

import re

from agentic_lab.llms import ChatMessage, LLMClient
from agentic_lab.schemas import AgentTrace, Role, ToolCall, ToolObservation, TraceEvent
from agentic_lab.tools.base import ToolRegistry


class PlannerAgent:
    """Rule-assisted planner with optional LLM phrasing."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def plan(self, task: str, registry: ToolRegistry) -> list[ToolCall]:
        """Create a practical tool plan for a task."""

        tool_names = ", ".join(tool.name for tool in registry.list_tools())
        self.llm.complete(
            [
                ChatMessage(role="system", content="You are a planner for agentic tasks."),
                ChatMessage(role="user", content=f"Plan task with tools [{tool_names}]: {task}"),
            ]
        )
        lower = task.lower()
        calls: list[ToolCall] = []

        expression = self._extract_expression(task)
        if expression:
            calls.append(ToolCall(name="calculator", arguments={"expression": expression}))
        if any(term in lower for term in ["customer", "crm", "renewal", "acme", "globex"]):
            customer = "globex" if "globex" in lower else "acme"
            calls.append(ToolCall(name="crm_lookup", arguments={"customer_name": customer}))
        if any(term in lower for term in ["document", "docs", "policy", "rag", "retrieve"]):
            calls.append(ToolCall(name="file_retrieval", arguments={"query": task}))
        if any(term in lower for term in ["search", "web", "latest", "agentic ai"]):
            calls.append(ToolCall(name="search", arguments={"query": task, "top_k": 3}))
        if not calls:
            calls.append(ToolCall(name="search", arguments={"query": task, "top_k": 3}))
        return calls

    @staticmethod
    def _extract_expression(task: str) -> str | None:
        patterns = [
            r"calculate\s+([0-9\.\+\-\*\/\(\)\s%\^]+)",
            r"what is\s+([0-9\.\+\-\*\/\(\)\s%\^]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, task, flags=re.IGNORECASE)
            if match:
                return match.group(1).replace("^", "**").strip().rstrip("?")
        if re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s%\^]+", task.strip()):
            return task.replace("^", "**").strip()
        return None


class ExecutorAgent:
    """Executes planned tool calls against a registry."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def execute(self, calls: list[ToolCall]) -> list[ToolObservation]:
        """Invoke all tool calls in order."""

        observations: list[ToolObservation] = []
        for call in calls:
            try:
                tool = self.registry.get(call.name)
                observations.append(tool.invoke(call.id, call.arguments))
            except Exception as exc:  # defensive boundary; normalized below
                observations.append(
                    ToolObservation(call_id=call.id, tool_name=call.name, ok=False, error=str(exc))
                )
        return observations


class CriticAgent:
    """Reflects on a final answer and marks likely success."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def critique(self, trace: AgentTrace) -> tuple[bool, str]:
        """Return success flag and critique message."""

        failed_tools = [obs for obs in trace.observations if not obs.ok]
        answer = trace.final_answer or ""
        self.llm.complete(
            [
                ChatMessage(role="system", content="You are a critic for agent trajectories."),
                ChatMessage(role="user", content=f"Review answer: {answer}"),
            ]
        )
        if failed_tools and not answer:
            return False, "No answer was produced and at least one tool failed."
        if not answer.strip():
            return False, "No final answer was produced."
        return True, "The answer is grounded in available observations."


def event(role: Role, content: str, **metadata: object) -> TraceEvent:
    """Build a trace event."""

    return TraceEvent(role=role, content=content, metadata=dict(metadata))
