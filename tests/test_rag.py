from pathlib import Path

from agentic_lab.rag.evaluate import RetrievalCase, evaluate_retrieval
from agentic_lab.rag.pipeline import RAGPipeline


def test_rag_ingest_and_retrieve(tmp_path: Path) -> None:
    (tmp_path / "rag.md").write_text(
        "Retrieval augmented generation uses chunks.", encoding="utf-8"
    )
    pipeline = RAGPipeline()

    chunks = pipeline.ingest(tmp_path, chunk_size=80, overlap=10)
    results = pipeline.retrieve("retrieval chunks", top_k=1)

    assert chunks
    assert results[0].chunk.document_id == "rag.md"


def test_retrieval_evaluation_hit(tmp_path: Path) -> None:
    (tmp_path / "eval.md").write_text("Grounded retrieval evaluation.", encoding="utf-8")
    pipeline = RAGPipeline()
    pipeline.ingest(tmp_path, chunk_size=80, overlap=10)

    [result] = evaluate_retrieval(
        pipeline, [RetrievalCase(query="grounded retrieval", expected_document_ids=["eval.md"])]
    )

    assert result.hit
