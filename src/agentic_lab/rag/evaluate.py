"""Retrieval evaluation helpers."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentic_lab.rag.pipeline import RAGPipeline


class RetrievalCase(BaseModel):
    """Expected retrieval case."""

    query: str
    expected_document_ids: list[str] = Field(default_factory=list)


class RetrievalEvalResult(BaseModel):
    """Retrieval evaluation metrics."""

    query: str
    hit: bool
    retrieved_document_ids: list[str]


def evaluate_retrieval(
    pipeline: RAGPipeline, cases: list[RetrievalCase], top_k: int = 3
) -> list[RetrievalEvalResult]:
    """Run hit-rate style retrieval evaluation."""

    results: list[RetrievalEvalResult] = []
    for case in cases:
        retrieved = pipeline.retrieve(case.query, top_k=top_k)
        ids = [result.chunk.document_id for result in retrieved]
        results.append(
            RetrievalEvalResult(
                query=case.query,
                hit=any(expected in ids for expected in case.expected_document_ids),
                retrieved_document_ids=ids,
            )
        )
    return results
