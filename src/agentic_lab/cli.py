"""Command line interface for local experimentation."""

from __future__ import annotations

from pathlib import Path

import typer

from agentic_lab.evals import load_benchmark, run_benchmark, write_report
from agentic_lab.runtime import AgentRuntime, TraceStore
from agentic_lab.training import export_preference_pairs_jsonl, export_sft_jsonl

app = typer.Typer(help="Agentic Lab CLI")


@app.command()
def run(task: str, checkpoint: bool = False) -> None:
    """Run an agent task."""

    trace = AgentRuntime().run(task, require_human_checkpoint=checkpoint)
    typer.echo(trace.model_dump_json(indent=2))


@app.command()
def eval(
    benchmark: Path = Path("examples/benchmarks/sample_tasks.json"),
    output: Path = Path(".agentic_lab/reports/eval_report.json"),
) -> None:
    """Run benchmark evaluation and write a report."""

    report = run_benchmark(load_benchmark(benchmark))
    write_report(report, output)
    typer.echo(f"Wrote evaluation report to {output}")


@app.command()
def export_dataset(
    trace_dir: Path = Path(".agentic_lab/traces"),
    output_dir: Path = Path(".agentic_lab/datasets"),
) -> None:
    """Export SFT and preference JSONL files from traces."""

    store = TraceStore(trace_dir)
    sft = export_sft_jsonl(store, output_dir / "sft.jsonl")
    prefs = export_preference_pairs_jsonl(store, output_dir / "preference_pairs.jsonl")
    typer.echo(f"Wrote {sft} and {prefs}")
