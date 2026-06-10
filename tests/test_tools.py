from pathlib import Path

from agentic_lab.tools.calculator import CalculatorTool
from agentic_lab.tools.crm import MockCRMTool
from agentic_lab.tools.file_retrieval import FileRetrievalTool


def test_calculator_tool_evaluates_safe_expression() -> None:
    tool = CalculatorTool()
    obs = tool.invoke("1", {"expression": "(12 + 8) / 5"})

    assert obs.ok
    assert obs.output is not None
    assert obs.output["result"] == 4.0


def test_calculator_tool_rejects_unsafe_expression() -> None:
    tool = CalculatorTool()
    obs = tool.invoke("1", {"expression": "__import__('os').system('echo bad')"})

    assert not obs.ok
    assert obs.error


def test_crm_lookup_returns_customer() -> None:
    tool = MockCRMTool()
    obs = tool.invoke("1", {"customer_name": "Acme Corp"})

    assert obs.ok
    assert obs.output is not None
    assert obs.output["renewal_date"] == "2026-09-15"


def test_file_retrieval_finds_text(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("RAG evaluation uses retrieval hit rate.", encoding="utf-8")
    tool = FileRetrievalTool()
    obs = tool.invoke("1", {"query": "retrieval", "root_dir": str(tmp_path)})

    assert obs.ok
    assert obs.output is not None
    assert obs.output["matches"][0]["score"] > 0
