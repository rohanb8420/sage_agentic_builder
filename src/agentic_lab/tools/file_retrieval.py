"""Local file/document retrieval tool."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from agentic_lab.tools.base import Tool, ToolError


class FileRetrievalInput(BaseModel):
    """Input for local document search."""

    query: str = Field(min_length=1)
    root_dir: str = "examples/docs"
    top_k: int = Field(default=3, ge=1, le=10)


class FileMatch(BaseModel):
    """Matched file snippet."""

    path: str
    snippet: str
    score: int


class FileRetrievalOutput(BaseModel):
    """Local retrieval result."""

    query: str
    matches: list[FileMatch]


class FileRetrievalTool(Tool[FileRetrievalInput, FileRetrievalOutput]):
    """Search plain text and markdown files in a local directory."""

    name = "file_retrieval"
    description = "Retrieve relevant snippets from local .txt and .md documents."
    input_model = FileRetrievalInput
    output_model = FileRetrievalOutput

    def run(self, args: FileRetrievalInput) -> FileRetrievalOutput:
        root = Path(args.root_dir).resolve()
        if not root.exists():
            raise ToolError(f"Document root does not exist: {root}")
        terms = [term.lower() for term in args.query.split()]
        matches: list[FileMatch] = []
        for path in sorted(list(root.rglob("*.md")) + list(root.rglob("*.txt"))):
            text = path.read_text(encoding="utf-8")
            lower = text.lower()
            score = sum(lower.count(term) for term in terms)
            if score <= 0:
                continue
            index = min((lower.find(term) for term in terms if lower.find(term) >= 0), default=0)
            snippet = text[max(0, index - 80) : index + 220].replace("\n", " ").strip()
            matches.append(FileMatch(path=str(path), snippet=snippet, score=score))
        matches.sort(key=lambda match: (-match.score, match.path))
        return FileRetrievalOutput(query=args.query, matches=matches[: args.top_k])
