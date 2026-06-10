"""Export SFT and preference-pair JSONL datasets from stored traces."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_lab.runtime import TraceStore  # noqa: E402
from agentic_lab.training import export_preference_pairs_jsonl, export_sft_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", type=Path, default=Path(".agentic_lab/traces"))
    parser.add_argument("--output-dir", type=Path, default=Path(".agentic_lab/datasets"))
    args = parser.parse_args()

    store = TraceStore(args.trace_dir)
    sft = export_sft_jsonl(store, args.output_dir / "sft.jsonl")
    prefs = export_preference_pairs_jsonl(store, args.output_dir / "preference_pairs.jsonl")
    print(f"Wrote {sft}")
    print(f"Wrote {prefs}")


if __name__ == "__main__":
    main()
