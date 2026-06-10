# Architecture

```mermaid
flowchart TD
    Client[CLI or FastAPI Client] --> API[FastAPI API]
    API --> Runtime[AgentRuntime]
    Runtime --> Graph[TaskStateGraph]
    Graph --> Planner[Planner Agent]
    Graph --> Checkpoint[Human Checkpoint]
    Graph --> Executor[Executor Agent]
    Graph --> Critic[Reflection/Critic Agent]
    Planner --> LLM[OpenAI-Compatible LLM or MockLLM]
    Critic --> LLM
    Executor --> Registry[Tool Registry]
    Registry --> Calc[Calculator Tool]
    Registry --> Search[Search Adapter]
    Registry --> Files[File Retrieval Tool]
    Registry --> CRM[Mock CRM Tool]
    Runtime --> Memory[In-Memory Memory]
    Runtime --> Traces[TraceStore JSON]
    Traces --> Training[Dataset Exports]
    Traces --> Evals[Evaluation Reports]
    Files --> RAG[RAG Pipeline]
    RAG --> Embed[Embedding Provider]
    RAG --> Store[Vector Store]
```

## Runtime Flow

1. The planner converts the task into typed `ToolCall` records.
2. If requested, the graph pauses after planning and persists a checkpointed trace.
3. The executor validates tool inputs, invokes tools, and stores typed observations.
4. The synthesizer creates a final answer from observations.
5. The critic marks likely success and records feedback.
6. The trace store persists the trajectory for inspection, evaluation, and training export.

## Design Principles

- Keep provider boundaries narrow: LLMs, embeddings, search, and vector stores are swappable.
- Make every tool typed and explicit through Pydantic models.
- Store trajectories in a model-neutral schema before creating training datasets.
- Prefer deterministic local defaults so tests and examples work without secrets.
