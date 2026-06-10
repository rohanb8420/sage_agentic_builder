"""Trajectory dataset builders."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from agentic_lab.runtime.traces import TraceStore
from agentic_lab.schemas import AgentTrace


class SFTRecord(BaseModel):
    """Supervised fine-tuning chat record."""

    messages: list[dict[str, str]]


class PreferencePair(BaseModel):
    """Preference pair for DPO/RLHF-style training."""

    prompt: str
    chosen: str
    rejected: str
    metadata: dict[str, str]


def successful_traces(store: TraceStore) -> list[AgentTrace]:
    """Return successful traces."""

    return [trace for trace in store.list() if trace.success is True and trace.final_answer]


def failed_traces(store: TraceStore) -> list[AgentTrace]:
    """Return failed traces."""

    return [trace for trace in store.list() if trace.success is False and trace.final_answer]


def export_sft_jsonl(store: TraceStore, output_path: Path) -> Path:
    """Export successful trajectories as OpenAI-style chat JSONL."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for trace in successful_traces(store):
            record = SFTRecord(
                messages=[
                    {"role": "system", "content": "You are a tool-using agent."},
                    {"role": "user", "content": trace.task},
                    {"role": "assistant", "content": trace.final_answer or ""},
                ]
            )
            file.write(record.model_dump_json() + "\n")
    return output_path


def export_preference_pairs_jsonl(store: TraceStore, output_path: Path) -> Path:
    """Export simple chosen/rejected pairs by matching successes and failures."""

    successes = {trace.task: trace for trace in successful_traces(store)}
    failures = {trace.task: trace for trace in failed_traces(store)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for task, good_trace in successes.items():
            bad_trace = failures.get(task)
            if not bad_trace:
                continue
            pair = PreferencePair(
                prompt=task,
                chosen=good_trace.final_answer or "",
                rejected=bad_trace.final_answer or "",
                metadata={
                    "chosen_trace_id": good_trace.trace_id,
                    "rejected_trace_id": bad_trace.trace_id,
                },
            )
            file.write(pair.model_dump_json() + "\n")
    return output_path
