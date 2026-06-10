"""RAG ingestion and retrieval pipeline."""

from __future__ import annotations

from pathlib import Path

from agentic_lab.rag.chunking import chunk_documents
from agentic_lab.rag.documents import Chunk, ingest_directory
from agentic_lab.rag.embeddings import EmbeddingProvider, HashEmbeddingProvider
from agentic_lab.rag.vectorstores import InMemoryVectorStore, RetrievalResult, VectorStore


class RAGPipeline:
    """Small RAG pipeline with swappable embedding and vector store dependencies."""

    def __init__(
        self,
        embeddings: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embeddings = embeddings or HashEmbeddingProvider()
        self.vector_store = vector_store or InMemoryVectorStore()
        self.chunks: list[Chunk] = []

    def ingest(self, root: Path, chunk_size: int = 600, overlap: int = 80) -> list[Chunk]:
        """Ingest documents into the vector store."""

        documents = ingest_directory(root)
        chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
        vectors = self.embeddings.embed([chunk.text for chunk in chunks])
        self.vector_store.add(chunks, vectors)
        self.chunks.extend(chunks)
        return chunks

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Retrieve relevant chunks for a query."""

        [query_vector] = self.embeddings.embed([query])
        return self.vector_store.search(query_vector, top_k=top_k)
