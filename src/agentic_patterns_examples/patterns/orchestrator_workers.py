"""Orchestrator-workers: plan subtasks, run a worker per subtask, synthesize. Calls = 2 + k."""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..llm import LLM


@dataclass
class OrchestratorResult:
    subtasks: list[str]
    outputs: list[str]
    answer: str


def _split(text: str, limit: int) -> list[str]:
    start, end = text.find("["), text.rfind("]")
    try:
        items = json.loads(text[start : end + 1])
        parsed = [str(item).strip() for item in items if str(item).strip()]
    except (ValueError, TypeError):
        parsed = [line.strip("-* \t") for line in text.splitlines() if line.strip("-* \t")]
    return parsed[:limit]


def run(llm: LLM, task: str, max_subtasks: int = 5) -> OrchestratorResult:
    plan = llm.complete(
        [
            {
                "role": "user",
                "content": f"Split this task into at most {max_subtasks} independent subtasks.\n"
                f"Reply with a JSON list of strings only.\n\nTask: {task}",
            }
        ]
    )
    subtasks = _split(plan, max_subtasks) or [task]
    outputs = [
        llm.complete(
            [{"role": "user", "content": f"Overall task: {task}\n\nDo only this subtask: {sub}"}]
        )
        for sub in subtasks
    ]
    parts = "\n\n".join(
        f"Subtask: {s}\nResult: {o}" for s, o in zip(subtasks, outputs, strict=True)
    )
    answer = llm.complete(
        [
            {
                "role": "user",
                "content": f"Task: {task}\n\nCombine these results into one answer:\n\n{parts}",
            }
        ]
    )
    return OrchestratorResult(subtasks, outputs, answer)
