"""Evaluator-optimizer: generate, judge, revise until PASS or `max_rounds`. Calls = 2 to 1 + 2n."""

from __future__ import annotations

from dataclasses import dataclass

from ..llm import LLM


@dataclass
class EvalResult:
    output: str
    passed: bool
    rounds: int


def run(llm: LLM, task: str, criteria: str, max_rounds: int = 3) -> EvalResult:
    """The judge replies `PASS` or `FAIL: <feedback>`; feedback goes into the next revision."""
    draft = llm.complete([{"role": "user", "content": task}])
    for round_number in range(1, max_rounds + 1):
        verdict = llm.complete(
            [
                {
                    "role": "user",
                    "content": f"Criteria: {criteria}\n\nCandidate:\n{draft}\n\n"
                    "Reply `PASS` if it meets the criteria, else `FAIL: <what to fix>`.",
                }
            ]
        ).strip()
        if verdict.upper().startswith("PASS"):
            return EvalResult(draft, passed=True, rounds=round_number)
        draft = llm.complete(
            [
                {
                    "role": "user",
                    "content": f"Task: {task}\n\nPrevious attempt:\n{draft}\n\n"
                    f"Feedback: {verdict}\n\nWrite an improved version.",
                }
            ]
        )
    return EvalResult(draft, passed=False, rounds=max_rounds)
