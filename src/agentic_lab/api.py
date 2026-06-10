"""FastAPI application for running tasks, inspecting traces, and launching evals."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from agentic_lab.config import get_settings
from agentic_lab.evals import load_benchmark, run_benchmark
from agentic_lab.runtime import AgentRuntime, TraceStore
from agentic_lab.schemas import EvaluationReport, TaskRequest, TaskResponse

app = FastAPI(title="Agentic Lab", version="0.1.0")


def get_runtime() -> AgentRuntime:
    """Create a runtime using process settings."""

    return AgentRuntime()


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""

    return {"status": "ok"}


@app.post("/tasks", response_model=TaskResponse)
def run_task(request: TaskRequest) -> TaskResponse:
    """Run an agent task."""

    trace = get_runtime().run(
        request.task, require_human_checkpoint=request.require_human_checkpoint
    )
    status = "checkpoint_required" if trace.success is None else "completed"
    return TaskResponse(
        trace_id=trace.trace_id, status=status, final_answer=trace.final_answer, trace=trace
    )


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str) -> dict[str, object]:
    """Inspect a stored trace."""

    store = TraceStore(Path(get_settings().trace_dir))
    trace = store.get(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace not found")
    return trace.model_dump(mode="json")


@app.post("/evals/run", response_model=EvaluationReport)
def run_evals(benchmark_path: str = "examples/benchmarks/sample_tasks.json") -> EvaluationReport:
    """Run the evaluation suite from a benchmark JSON file."""

    path = Path(benchmark_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Benchmark not found: {benchmark_path}")
    return run_benchmark(load_benchmark(path), runtime=get_runtime())
