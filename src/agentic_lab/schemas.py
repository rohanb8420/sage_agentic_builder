"""Shared Pydantic schemas for agent runtime, API, evaluation, and training."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""

    return datetime.now(UTC)


class Role(StrEnum):
    """Trace event roles."""

    SYSTEM = "system"
    USER = "user"
    PLANNER = "planner"
    EXECUTOR = "executor"
    TOOL = "tool"
    CRITIC = "critic"


class ToolCall(BaseModel):
    """A typed request to invoke a tool."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolObservation(BaseModel):
    """Result of a tool invocation."""

    call_id: str
    tool_name: str
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float = 0.0


class TraceEvent(BaseModel):
    """Single event in an agent trajectory."""

    role: Role
    content: str
    timestamp: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentTrace(BaseModel):
    """A complete task trajectory for inspection and training data export."""

    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    task: str
    events: list[TraceEvent] = Field(default_factory=list)
    plan: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    observations: list[ToolObservation] = Field(default_factory=list)
    final_answer: str | None = None
    success: bool | None = None
    cost_estimate_usd: float = 0.0
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=utc_now)


class TaskRequest(BaseModel):
    """Request body for running an agent task."""

    task: str = Field(min_length=1)
    require_human_checkpoint: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskResponse(BaseModel):
    """Response body for completed or checkpointed tasks."""

    trace_id: str
    status: str
    final_answer: str | None
    trace: AgentTrace


class BenchmarkTask(BaseModel):
    """Evaluation benchmark task definition."""

    id: str
    task: str
    expected_answer_contains: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    hallucination_forbidden_terms: list[str] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    """Metrics for a single benchmark task."""

    task_id: str
    success: bool
    tool_accuracy: float
    hallucination_pass: bool
    latency_ms: float
    cost_estimate_usd: float
    final_answer: str
    trace_id: str
    notes: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """Aggregate evaluation report."""

    generated_at: datetime = Field(default_factory=utc_now)
    results: list[EvaluationResult]
    task_success_rate: float
    mean_tool_accuracy: float
    hallucination_pass_rate: float
    total_cost_estimate_usd: float
    mean_latency_ms: float
