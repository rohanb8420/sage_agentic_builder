# Training and Improvement Layer

Agentic Lab does not fine-tune a model locally. It prepares data artifacts that
can be reviewed, filtered, and uploaded to a provider-specific training system.

## Trajectories

Each run stores:

- user task
- plan
- tool calls
- observations
- final answer
- success/failure signal
- latency and cost estimate

Traces are saved under `.agentic_lab/traces` by default.

## SFT Export

Successful traces can become supervised fine-tuning examples:

```bash
agentic-lab export-dataset
```

Output: `.agentic_lab/datasets/sft.jsonl`

## Preference Pairs

If you have successful and failed traces for the same prompt, the exporter writes
chosen/rejected pairs for DPO or RLHF-style workflows:

```bash
python scripts/export_datasets.py
```

Output: `.agentic_lab/datasets/preference_pairs.jsonl`

## Prompt Optimization

`agentic_lab.training.prompt_optimization.suggest_prompt_improvements` provides a
small example of mining failure traces for prompt improvement ideas. In a larger
system, replace this with an evaluator-backed optimization loop.
