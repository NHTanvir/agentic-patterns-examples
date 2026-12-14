"""Reflexion: retry with a memory of lessons from failed attempts. Calls = a + failures kept."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..llm import LLM

Check = Callable[[str], tuple[bool, str]]


@dataclass
class ReflexionResult:
    answer: str
    passed: bool
    attempts: int
    memory: list[str] = field(default_factory=list)


def run(llm: LLM, task: str, check: Check, max_attempts: int = 3) -> ReflexionResult:
    """`check(answer)` is outside feedback (tests, a validator) returning (passed, message)."""
    memory: list[str] = []
    answer = ""
    for attempt in range(1, max_attempts + 1):
        prompt = f"Task: {task}"
        if memory:
            lessons = "\n".join(f"- {lesson}" for lesson in memory)
            prompt += f"\n\nLessons from earlier failed attempts:\n{lessons}"
        answer = llm.complete([{"role": "user", "content": prompt}])
        passed, feedback = check(answer)
        if passed:
            return ReflexionResult(answer, True, attempt, memory)
        if attempt < max_attempts:
            lesson = llm.complete(
                [
                    {
                        "role": "user",
                        "content": f"Task: {task}\n\nYour answer:\n{answer}\n\n"
                        f"It failed: {feedback}\n\n"
                        "Write one short lesson for the next attempt.",
                    }
                ]
            )
            memory.append(lesson.strip())
    return ReflexionResult(answer, False, max_attempts, memory)
