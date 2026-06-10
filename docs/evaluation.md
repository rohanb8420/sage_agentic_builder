# Evaluation

The benchmark runner loads tasks from JSON and computes:

- task success
- expected tool accuracy
- hallucination forbidden-term checks
- latency
- cost estimate

Run:

```bash
agentic-lab eval
```

Reports are JSON and can be checked into CI as regression artifacts or compared
over time by a dashboard.
