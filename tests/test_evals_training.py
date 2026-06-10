from pathlib import Path

from agentic_lab.evals import load_benchmark, run_benchmark
from agentic_lab.runtime import AgentRuntime, TraceStore
from agentic_lab.training import export_sft_jsonl


def test_benchmark_runs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTIC_LAB_TRACE_DIR", str(tmp_path))
    tasks = load_benchmark(Path("examples/benchmarks/sample_tasks.json"))
    report = run_benchmark(tasks, runtime=AgentRuntime(trace_store=TraceStore(tmp_path)))

    assert len(report.results) == 3
    assert report.task_success_rate >= 0.66
    assert report.mean_tool_accuracy == 1.0


def test_sft_export_writes_successful_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTIC_LAB_TRACE_DIR", str(tmp_path / "traces"))
    store = TraceStore(tmp_path / "traces")
    runtime = AgentRuntime(trace_store=store)
    runtime.run("Calculate (12 + 8) / 5")

    output = export_sft_jsonl(store, tmp_path / "datasets" / "sft.jsonl")

    assert output.exists()
    assert output.read_text(encoding="utf-8").strip()
