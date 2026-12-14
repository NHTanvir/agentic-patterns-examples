# agentic-patterns-examples vs all-agentic-architectures

[FareedKhan-dev/all-agentic-architectures](https://github.com/FareedKhan-dev/all-agentic-architectures) is the larger project. This page is an honest comparison; pick the one that fits your goal.

| | agentic-patterns-examples | all-agentic-architectures |
|---|---|---|
| Patterns | 12 | 36 (Reflection, Reflexion, LATS, GraphRAG, MemGPT and more) |
| Framework | None; plain Python and one `LLM` method | LangChain and LangGraph |
| Runtime dependencies | None | `langchain-core`, `langchain`, `langgraph`, `langsmith`, `pydantic` and others |
| Format | One `.py` file per pattern | Executed Jupyter notebooks and `Architecture` classes |
| Models | Any OpenAI-compatible endpoint, including local | Providers through `langchain-*` extras |
| Tests | Offline and deterministic with `ScriptedLLM`, no key | Real-run notebooks |
| Cost information | Generated call counts per pattern | Not the focus |
| Benchmarks | None | 17-task benchmark leaderboard |

## Use agentic-patterns-examples when

- You want to learn one pattern and copy it into a codebase that has no agent framework.
- You want to know what a pattern costs in LLM calls before you pick it.
- You want tests that run in CI without a key.

## Use all-agentic-architectures when

- You want advanced architectures such as LATS, GraphRAG or MemGPT-style memory. They are out of scope here.
- You are already on LangGraph and want implementations that fit it.
- You want executed notebooks that show real model output, or its benchmark comparison.
