# Agentic Lab

Agentic Lab is a compact Python 3.11+ repository for experimenting with modern
agentic AI systems. It demonstrates planning, typed tool execution, reflection,
memory, task graph checkpoints, RAG, evaluation, and training data preparation.

The default runtime is fully local and deterministic. If `OPENAI_API_KEY` is set,
the LLM wrapper calls an OpenAI-compatible `/chat/completions` endpoint.

## Features

- FastAPI service with task, trace, and evaluation endpoints
- Planner, executor, and critic agents
- Typed tools with normalized error handling
- In-memory session memory and file-backed trace storage
- Human-in-the-loop checkpoint support after planning
- RAG ingestion, chunking, embeddings, vector store abstractions, and retrieval evals
- Benchmark runner with success, tool accuracy, hallucination, latency, and cost metrics
- Training data exports for SFT JSONL and preference pairs
- Docker, docker-compose, pytest, ruff, black, and mypy configuration

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

Run tests:

```bash
pytest
```

Run the API:

```bash
uvicorn agentic_lab.api:app --reload
```

Open `http://localhost:8000/docs`.

Run a task from the CLI:

```bash
agentic-lab run "Calculate (12 + 8) / 5"
agentic-lab run "Look up the Acme customer renewal and summarize risk"
agentic-lab run "Retrieve document guidance about RAG evaluation"
```

Run evaluations:

```bash
agentic-lab eval
python scripts/run_eval.py --benchmark examples/benchmarks/sample_tasks.json
```

Export datasets from stored traces:

```bash
agentic-lab export-dataset
python scripts/export_datasets.py --trace-dir .agentic_lab/traces --output-dir .agentic_lab/datasets
```

## Docker

```bash
docker compose up --build
```

The API is served on `http://localhost:8000`.

## API Examples

```bash
curl -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -d "{\"task\":\"Look up Acme in the CRM and summarize renewal risk\"}"
```

```bash
curl -X POST "http://localhost:8000/evals/run?benchmark_path=examples/benchmarks/sample_tasks.json"
```

## Extending

- Add tools by subclassing `Tool[InputModel, OutputModel]` in `src/agentic_lab/tools`.
- Replace `MockSearchTool` with a real search adapter behind the same typed interface.
- Swap `HashEmbeddingProvider` for a provider API and keep `RAGPipeline` unchanged.
- Implement production FAISS or Chroma persistence in `rag/vectorstores.py`.
- Add benchmark tasks in `examples/benchmarks/sample_tasks.json`.

See [docs/architecture.md](docs/architecture.md) and [docs/training.md](docs/training.md).
