"""Benchmark runner and report generation."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_lab.evals.metrics import hallucination_pass, task_success, tool_accuracy
from agentic_lab.runtime import AgentRuntime
from agentic_lab.schemas import BenchmarkTask, EvaluationReport, EvaluationResult


def load_benchmark(path: Path) -> list[BenchmarkTask]:
    """Load benchmark tasks from JSON."""

    data = json.loads(path.read_text(encoding="utf-8"))
    return [BenchmarkTask.model_validate(item) for item in data["tasks"]]


def run_benchmark(
    tasks: list[BenchmarkTask], runtime: AgentRuntime | None = None
) -> EvaluationReport:
    """Run benchmark tasks and aggregate metrics."""

    runtime = runtime or AgentRuntime()
    results: list[EvaluationResult] = []
    for task in tasks:
        trace = runtime.run(task.task)
        success, notes = task_success(trace, task)
        tool_score = tool_accuracy(trace, task)
        hallucination_ok = hallucination_pass(trace, task)
        results.append(
            EvaluationResult(
                task_id=task.id,
                success=success,
                tool_accuracy=tool_score,
                hallucination_pass=hallucination_ok,
                latency_ms=trace.latency_ms,
                cost_estimate_usd=trace.cost_estimate_usd,
                final_answer=trace.final_answer or "",
                trace_id=trace.trace_id,
                notes=notes,
            )
        )

    count = len(results) or 1
    return EvaluationReport(
        results=results,
        task_success_rate=sum(1 for result in results if result.success) / count,
        mean_tool_accuracy=sum(result.tool_accuracy for result in results) / count,
        hallucination_pass_rate=sum(1 for result in results if result.hallucination_pass) / count,
        total_cost_estimate_usd=sum(result.cost_estimate_usd for result in results),
        mean_latency_ms=sum(result.latency_ms for result in results) / count,
    )


def write_report(report: EvaluationReport, path: Path) -> Path:
    """Write report JSON to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path
