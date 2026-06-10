"""Search tool interface and deterministic mock implementation."""

from __future__ import annotations

from abc import abstractmethod

from pydantic import BaseModel, Field

from agentic_lab.tools.base import Tool


class SearchInput(BaseModel):
    """Search query input."""

    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class SearchResult(BaseModel):
    """Single search result."""

    title: str
    url: str
    snippet: str


class SearchOutput(BaseModel):
    """Search result list."""

    query: str
    results: list[SearchResult]


class SearchTool(Tool[SearchInput, SearchOutput]):
    """Abstract adapter for web/search providers."""

    name = "search"
    description = "Search an external or mocked information source."
    input_model = SearchInput
    output_model = SearchOutput

    @abstractmethod
    def run(self, args: SearchInput) -> SearchOutput:
        """Execute a search query."""


class MockSearchTool(SearchTool):
    """Offline search implementation for tests and local examples."""

    def __init__(self, corpus: dict[str, str] | None = None) -> None:
        self.corpus = corpus or {
            "agentic ai": (
                "Agentic AI systems plan, call tools, remember context, and evaluate outcomes."
            ),
            "crm acme": "Acme Corp is an enterprise customer with renewal due on 2026-09-15.",
            "rag": "Retrieval augmented generation grounds model answers in retrieved documents.",
        }

    def run(self, args: SearchInput) -> SearchOutput:
        query_terms = set(args.query.lower().split())
        scored: list[tuple[int, str, str]] = []
        for title, body in self.corpus.items():
            haystack = f"{title} {body}".lower()
            score = sum(1 for term in query_terms if term in haystack)
            if score:
                scored.append((score, title, body))
        if not scored:
            scored = [(0, "No exact match", "No mock result matched the query.")]
        scored.sort(key=lambda item: (-item[0], item[1]))
        results = [
            SearchResult(title=title.title(), url=f"mock://search/{title}", snippet=body)
            for _, title, body in scored[: args.top_k]
        ]
        return SearchOutput(query=args.query, results=results)
