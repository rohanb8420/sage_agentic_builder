from pathlib import Path

from agentic_lab.runtime import AgentRuntime, TraceStore
from agentic_lab.tools import default_tools


def test_runtime_completes_calculator_task(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTIC_LAB_TRACE_DIR", str(tmp_path))
    runtime = AgentRuntime(registry=default_tools(), trace_store=TraceStore(tmp_path))

    trace = runtime.run("Calculate (12 + 8) / 5")

    assert trace.success is True
    assert trace.final_answer is not None
    assert "4.0" in trace.final_answer
    assert (tmp_path / f"{trace.trace_id}.json").exists()


def test_runtime_checkpoint_persists_partial_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTIC_LAB_TRACE_DIR", str(tmp_path))
    runtime = AgentRuntime(registry=default_tools(), trace_store=TraceStore(tmp_path))

    trace = runtime.run("Look up Acme", require_human_checkpoint=True)

    assert trace.success is None
    assert trace.final_answer is None
    assert trace.plan
    assert (tmp_path / f"{trace.trace_id}.json").exists()
