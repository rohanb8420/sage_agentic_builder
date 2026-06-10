"""Document models and ingestion."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A source document."""

    id: str
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable document chunk."""

    id: str
    document_id: str
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


def ingest_directory(root: Path) -> list[Document]:
    """Load .md and .txt files from a directory tree."""

    if not root.exists():
        return []
    documents: list[Document] = []
    for path in sorted(list(root.rglob("*.md")) + list(root.rglob("*.txt"))):
        text = path.read_text(encoding="utf-8")
        documents.append(
            Document(id=str(path.relative_to(root)), text=text, metadata={"path": str(path)})
        )
    return documents
