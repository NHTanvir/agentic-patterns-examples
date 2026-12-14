# agentic-patterns-examples — agentic AI design patterns in plain Python, no framework

Twelve agentic AI patterns, each a short dependency-free Python file you can read in five minutes and run against any model.

- **No framework, no runtime dependencies.** Each pattern is plain Python over a tiny `LLM` protocol. One stdlib `urllib` client talks to any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, LM Studio, OpenRouter).
- **One file per pattern, about 100 lines or less.** Read it top to bottom, copy it into your codebase, review it like normal code.
- **Offline, deterministic tests.** `ScriptedLLM` replays fixed outputs, so every stop condition, iteration cap and tool error path is tested with no API key.
- **Cost before you choose.** [`docs/costs.md`](docs/costs.md) is generated from scripted scenarios: LLM calls per pattern as a formula and a measured count, next to each pattern's failure modes.
- **Safe by default.** The only tools are a sandboxed calculator (AST whitelist) and read-only file access in one folder you opt into. Side-effect tools sit behind the `human_approval` gate.

## Install and run

```bash
uvx agentic-patterns-examples list

uvx agentic-patterns-examples run reflection "Explain DNS in two sentences" \
  --base-url http://localhost:11434/v1 --model qwen3:8b
```

Defaults come from the environment: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `APE_MODEL`.

```bash
uvx agentic-patterns-examples run react_loop "What is (17 * 23) + 5?" --trace trace.jsonl
uvx agentic-patterns-examples run react_loop "Summarise notes.txt" --sandbox ./docs
```

`--trace PATH` writes one JSON line per LLM call: pattern, step, prompt, output, ms.
`--max-steps` caps `react_loop` and `plan_and_execute`. `--sandbox DIR` turns on the read-only `read_file` tool for that folder.

## The patterns

| Pattern | File | What it does | LLM calls |
|---|---|---|---|
| Prompt chaining | `patterns/prompt_chaining.py` | Steps in order with a gate check between them | steps run |
| Routing | `patterns/routing.py` | Classify, then hand to a specialist prompt, with a fallback route | 2 |
| Parallelization | `patterns/parallelization.py` | Sectioning (parts at once) and voting (majority answer) | one per section / vote |
| Orchestrator-workers | `patterns/orchestrator_workers.py` | Plan subtasks, run a worker each, synthesize | 2 + k |
| Evaluator-optimizer | `patterns/evaluator_optimizer.py` | Generate, judge, revise until PASS or the round cap | 2 to 1 + 2n |
| ReAct loop | `patterns/react_loop.py` | JSON-in-text tool calls, errors fed back, `max_steps` | up to max_steps |
| Reflection | `patterns/reflection.py` | Draft, self-critique, revise n times | 1 + 2n |
| Reflexion | `patterns/reflexion.py` | Retries with a memory of lessons from failed attempts | attempts + lessons |
| Plan-and-execute | `patterns/plan_and_execute.py` | Plan, run each step, re-plan on failure | 1 + steps + re-plans |
| Chain-of-verification | `patterns/chain_of_verification.py` | Answer, check the facts independently, correct | 3 + q |
| Tree of thoughts | `patterns/tree_of_thoughts.py` | Breadth-first search with width/depth caps and scoring | see costs |
| Human approval | `patterns/human_approval.py` | y/n pause before side-effect tools | 0 |

Not sure which one to use? See [`docs/choose-a-pattern.md`](docs/choose-a-pattern.md).

## Use a pattern in your own code

```python
from agentic_patterns_examples import OpenAICompatible, calculator
from agentic_patterns_examples.patterns import react_loop

llm = OpenAICompatible("http://localhost:11434/v1", model="qwen3:8b")
result = react_loop.run(llm, "What is 12 * 12?", [calculator], max_steps=4)
print(result.answer)
```

The whole contract with a model is one method:

```python
class LLM(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...
```

Any object with that method works: wrap your own SDK client in five lines.

## Test without a model

```python
from agentic_patterns_examples import ScriptedLLM
from agentic_patterns_examples.patterns import reflection

llm = ScriptedLLM(["first draft", "too vague", "better draft"])
assert reflection.run(llm, "task", n=1).final == "better draft"
```

`ScriptedLLM` raises `ScriptExhausted` if called more often than scripted, so a runaway loop fails the test instead of hanging.

## For coding agents

```
When asked to add an agent loop, copy the matching file from src/agentic_patterns_examples/patterns/.
Keep its stop conditions (max_steps, target score) and the LLM protocol; do not add a framework.
Check cost first in docs/costs.md.
```

## Compared with all-agentic-architectures

[FareedKhan-dev/all-agentic-architectures](https://github.com/FareedKhan-dev/all-agentic-architectures) covers 36 architectures on LangGraph with executed notebooks and a benchmark leaderboard. This project covers 12, with no framework. See [`docs/vs-all-agentic-architectures.md`](docs/vs-all-agentic-architectures.md).

## What this is not

A framework, a graph runtime or a plugin system. No provider SDKs or native tool-calling APIs (JSON-in-text only). No vector databases, GraphRAG, MemGPT-style memory or browser agents. No notebooks. No shell or network tool is enabled by default. No benchmarks against live models.

## Development

```bash
uv sync
uv run ruff check . && uv run mypy && uv run pytest
uv run python scripts/gen_costs.py   # regenerate docs/costs.md
```

MIT licensed.
