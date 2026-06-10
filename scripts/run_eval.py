"""Run the sample benchmark and write a JSON report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_lab.evals import load_benchmark, run_benchmark, write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark", type=Path, default=Path("examples/benchmarks/sample_tasks.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path(".agentic_lab/reports/eval_report.json")
    )
    args = parser.parse_args()

    report = run_benchmark(load_benchmark(args.benchmark))
    write_report(report, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
