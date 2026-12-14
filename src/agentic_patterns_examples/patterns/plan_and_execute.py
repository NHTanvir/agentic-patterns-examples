"""Plan-and-execute: plan, run each step, re-plan on failure. Calls = 1 + steps run + re-plans."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from ..llm import LLM


@dataclass
class PlanResult:
    results: list[tuple[str, str]] = field(default_factory=list)
    replans: int = 0
    completed: bool = False


def _steps(text: str) -> list[str]:
    cleaned = (re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip() for line in text.splitlines())
    return [line for line in cleaned if line]


def run(
    llm: LLM,
    task: str,
    ok: Callable[[str], bool] | None = None,
    max_steps: int = 8,
    max_replans: int = 2,
) -> PlanResult:
    """A step fails when `ok(output)` is False (default: output does not start with `ERROR`)."""
    succeeded = ok or (lambda out: not out.strip().upper().startswith("ERROR"))
    ask = f"Task: {task}\n\nWrite a short plan, one step per line."
    plan = _steps(llm.complete([{"role": "user", "content": ask}]))
    result = PlanResult()
    while plan and len(result.results) < max_steps:
        step = plan.pop(0)
        done = "\n".join(f"{s} -> {o}" for s, o in result.results) or "nothing yet"
        output = llm.complete(
            [
                {
                    "role": "user",
                    "content": f"Task: {task}\n\nDone so far:\n{done}\n\nNow do this step: {step}\n"
                    "Start your reply with ERROR if the step cannot be done.",
                }
            ]
        )
        if succeeded(output):
            result.results.append((step, output))
            continue
        if result.replans >= max_replans:
            return result
        result.replans += 1
        ask = (
            f"Task: {task}\n\nDone so far:\n{done}\n\n"
            f"This step failed: {step}\nReason: {output}\n\n"
            "Write a new plan for the remaining work, one step per line."
        )
        plan = _steps(llm.complete([{"role": "user", "content": ask}]))
    result.completed = not plan
    return result
