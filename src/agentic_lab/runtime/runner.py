"""Agent runtime orchestration."""

from __future__ import annotations

import time
from pathlib import Path

from agentic_lab.agents import CriticAgent, ExecutorAgent, PlannerAgent
from agentic_lab.agents.base import event
from agentic_lab.config import get_settings
from agentic_lab.llms import OpenAICompatibleLLM
from agentic_lab.memory import InMemoryMemory
from agentic_lab.runtime.graph import GraphState, HumanCheckpointRequiredError, TaskStateGraph
from agentic_lab.runtime.traces import TraceStore
from agentic_lab.schemas import AgentTrace, Role
from agentic_lab.tools import default_tools
from agentic_lab.tools.base import ToolRegistry


class AgentRuntime:
    """Coordinates planning, tool execution, reflection, memory, and tracing."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        memory: InMemoryMemory | None = None,
        trace_store: TraceStore | None = None,
    ) -> None:
        settings = get_settings()
        llm = OpenAICompatibleLLM(settings)
        self.registry = registry or default_tools()
        self.memory = memory or InMemoryMemory()
        self.planner = PlannerAgent(llm)
        self.executor = ExecutorAgent(self.registry)
        self.critic = CriticAgent(llm)
        self.trace_store = trace_store or TraceStore(Path(settings.trace_dir))

    def run(self, task: str, require_human_checkpoint: bool = False) -> AgentTrace:
        """Run an agent task to completion unless a human checkpoint is requested."""

        started = time.perf_counter()
        trace = AgentTrace(task=task)
        trace.events.append(event(Role.USER, task))

        graph = TaskStateGraph()
        graph.add_node("plan", lambda state: self._plan(state, trace))
        if require_human_checkpoint:
            graph.add_node("checkpoint", lambda state: self._checkpoint(state, trace))
        graph.add_node("execute", lambda state: self._execute(state, trace))
        graph.add_node("synthesize", lambda state: self._synthesize(state, trace))
        graph.add_node("critique", lambda state: self._critique(state, trace))

        try:
            graph.run(GraphState(values={"task": task}))
        except HumanCheckpointRequiredError:
            trace.final_answer = None
            trace.success = None
            trace.events.append(event(Role.SYSTEM, "Run paused for human checkpoint."))
        finally:
            trace.latency_ms = (time.perf_counter() - started) * 1000
            self.trace_store.save(trace)
        return trace

    def _plan(self, state: GraphState, trace: AgentTrace) -> GraphState:
        calls = self.planner.plan(trace.task, self.registry)
        trace.tool_calls = calls
        trace.plan = [f"Call {call.name} with {call.arguments}" for call in calls]
        trace.events.append(event(Role.PLANNER, "\n".join(trace.plan), tool_count=len(calls)))
        return state

    def _checkpoint(self, state: GraphState, trace: AgentTrace) -> GraphState:
        checkpoint_id = f"{trace.trace_id}:after_plan"
        state.checkpoints.append(checkpoint_id)
        trace.events.append(
            event(
                Role.SYSTEM,
                "Human checkpoint requested after planning.",
                checkpoint_id=checkpoint_id,
            )
        )
        raise HumanCheckpointRequiredError(checkpoint_id)

    def _execute(self, state: GraphState, trace: AgentTrace) -> GraphState:
        observations = self.executor.execute(trace.tool_calls)
        trace.observations = list(observations)
        for observation in trace.observations:
            trace.events.append(
                event(
                    Role.TOOL,
                    observation.error or str(observation.output),
                    tool_name=observation.tool_name,
                    ok=observation.ok,
                )
            )
        return state

    def _synthesize(self, state: GraphState, trace: AgentTrace) -> GraphState:
        parts = []
        for observation in trace.observations:
            if observation.ok and observation.output:
                parts.append(f"{observation.tool_name}: {observation.output}")
            else:
                parts.append(f"{observation.tool_name} failed: {observation.error}")
        answer = "Based on the tool results, " + "; ".join(parts)
        trace.final_answer = answer
        trace.events.append(event(Role.EXECUTOR, answer))
        self.memory.append(event(Role.EXECUTOR, answer, trace_id=trace.trace_id))
        return state

    def _critique(self, state: GraphState, trace: AgentTrace) -> GraphState:
        success, critique = self.critic.critique(trace)
        trace.success = success
        trace.events.append(event(Role.CRITIC, critique, success=success))
        return state
