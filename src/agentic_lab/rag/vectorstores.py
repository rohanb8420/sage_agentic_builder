"""Vector store abstractions and local implementations."""

from __future__ import annotations

import math
from typing import Protocol

from pydantic import BaseModel

from agentic_lab.rag.documents import Chunk


class RetrievalResult(BaseModel):
    """A retrieved chunk with similarity score."""

    chunk: Chunk
    score: float


class VectorStore(Protocol):
    """Protocol for vector stores."""

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks and vectors."""

    def search(self, embedding: list[float], top_k: int = 5) -> list[RetrievalResult]:
        """Return nearest chunks."""


class InMemoryVectorStore:
    """In-memory cosine similarity vector store."""

    def __init__(self) -> None:
        self._items: list[tuple[Chunk, list[float]]] = []

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        self._items.extend(zip(chunks, embeddings, strict=True))

    def search(self, embedding: list[float], top_k: int = 5) -> list[RetrievalResult]:
        scored = [
            RetrievalResult(chunk=chunk, score=_cosine(embedding, vector))
            for chunk, vector in self._items
        ]
        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:top_k]


class FaissVectorStore:
    """Optional FAISS adapter placeholder with clear dependency error."""

    def __init__(self) -> None:
        try:
            import faiss  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Install agentic-lab[vector-faiss] to use FaissVectorStore."
            ) from exc
        self.faiss = faiss
        raise NotImplementedError("FAISS adapter scaffold is provided for extension.")


class ChromaVectorStore:
    """Optional Chroma adapter placeholder with clear dependency error."""

    def __init__(self) -> None:
        try:
            import chromadb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Install agentic-lab[vector-chroma] to use ChromaVectorStore."
            ) from exc
        self.chromadb = chromadb
        raise NotImplementedError("Chroma adapter scaffold is provided for extension.")


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(value * value for value in left)) or 1.0
    right_norm = math.sqrt(sum(value * value for value in right)) or 1.0
    return numerator / (left_norm * right_norm)
