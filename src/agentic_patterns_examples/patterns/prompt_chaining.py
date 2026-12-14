"""Prompt chaining: run steps in order, checking a gate between them. Calls = steps run."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..llm import LLM


@dataclass
class ChainResult:
    output: str
    completed: bool
    steps_run: int


def run(
    llm: LLM,
    task: str,
    steps: Sequence[str],
    gate: Callable[[str], bool] | None = None,
) -> ChainResult:
    """Each step sees the task and the previous output; a failed gate stops the chain."""
    passes = gate or (lambda text: bool(text.strip()))
    output = ""
    for number, instruction in enumerate(steps, start=1):
        prompt = f"Task: {task}\n\nInstruction: {instruction}"
        if output:
            prompt += f"\n\nPrevious output:\n{output}"
        output = llm.complete([{"role": "user", "content": prompt}])
        if not passes(output):
            return ChainResult(output, completed=False, steps_run=number)
    return ChainResult(output, completed=True, steps_run=len(steps))
