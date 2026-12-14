# Which agent pattern should I use?

Start with the simplest pattern that solves the problem. Each step down the table adds LLM calls and ways to fail. Call counts and failure modes are in [costs.md](costs.md).

| Your problem | Use | Why | Calls |
|---|---|---|---|
| The task splits into fixed stages (outline, write, polish) | `prompt_chaining` | Each step is simple; a gate stops bad output early | steps run |
| Inputs fall into clear categories that need different handling | `routing` | A cheap classification picks a specialist prompt | 2 |
| Independent parts can be done at the same time | `parallelization.sectioning` | Same latency as one call | one per section |
| One answer matters and a single call is unreliable | `parallelization.voting` | Majority vote on short, labelled answers | n |
| The subtasks are not known in advance | `orchestrator_workers` | The model plans, workers execute, one call combines | 2 + k |
| You can state what "good" means in words | `evaluator_optimizer` | A judge gives feedback until PASS | 2 to 1 + 2n |
| The model needs tools and decides the next move | `react_loop` | Tool results shape the next step | up to max_steps |
| One draft is rarely good enough | `reflection` | Self-critique then rewrite | 1 + 2n |
| You have an outside check (tests, a validator) and retries should learn | `reflexion` | Lessons from failures go into the next attempt | up to 2a - 1 |
| A long task needs steps tracked, and a step can fail | `plan_and_execute` | A written plan, re-planned on failure | 1 + steps + re-plans |
| The answer holds facts that may be wrong | `chain_of_verification` | Facts are re-checked without the draft in view | 3 + q |
| Several reasoning paths are worth exploring | `tree_of_thoughts` | Breadth-first search with scoring | grows with w^2 |
| A tool changes something outside the program | `human_approval` | A person confirms each side effect | 0 |

## Rules of thumb

- If a fixed sequence of calls works, do not use a loop. `prompt_chaining` and `routing` are cheaper and easier to debug than `react_loop`.
- Loops need a cap. Every loop here has one (`max_steps`, `max_rounds`, `max_attempts`, `max_replans`, `width`/`depth`). Keep it.
- A judge or a checker that is the same model as the writer shares its blind spots. `reflexion` is meant for an outside check; use `reflection` and `evaluator_optimizer` knowing the limit.
- Put `human_approval` in front of anything that writes, sends, spends or deletes.

## Reflection vs Reflexion

Reflection: the model critiques its own draft, then rewrites. Fixed cost, 1 + 2n calls, no outside signal.
Reflexion: an outside check says pass or fail; on failure the model writes a short lesson, and the next attempt sees all the lessons. Cost depends on how many attempts fail.

## Run a pattern on a local model

```bash
uvx agentic-patterns-examples run reflection "Explain DNS in two sentences" \
  --base-url http://localhost:11434/v1 --model qwen3:8b
```

Ollama, vLLM and LM Studio all serve `/v1/chat/completions`, so the same flags work for each. No API key is needed for a local server.

## Build a ReAct agent without LangChain

Copy `patterns/react_loop.py` and the `LLM` protocol from `llm.py`. The loop asks the model for one JSON object per turn, either `{"tool": ..., "input": ...}` or `{"answer": ...}`. Tool errors go back to the model as an observation, and `max_steps` ends the loop.
