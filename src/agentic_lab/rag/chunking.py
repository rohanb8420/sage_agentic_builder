"""Text chunking strategies."""

from __future__ import annotations

from agentic_lab.rag.documents import Chunk, Document


def chunk_documents(
    documents: list[Document], chunk_size: int = 600, overlap: int = 80
) -> list[Chunk]:
    """Split documents into character chunks with overlap."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[Chunk] = []
    for document in documents:
        start = 0
        index = 0
        while start < len(document.text):
            end = min(start + chunk_size, len(document.text))
            text = document.text[start:end].strip()
            if text:
                chunks.append(
                    Chunk(
                        id=f"{document.id}:{index}",
                        document_id=document.id,
                        text=text,
                        metadata=document.metadata | {"chunk_index": str(index)},
                    )
                )
            if end == len(document.text):
                break
            start = end - overlap
            index += 1
    return chunks
