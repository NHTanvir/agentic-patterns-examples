"""Reflection: draft, self-critique, revise, `n` times. Calls = 1 + 2n."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..llm import LLM


@dataclass
class ReflectionResult:
    final: str
    drafts: list[str] = field(default_factory=list)


def run(llm: LLM, task: str, n: int = 2) -> ReflectionResult:
    draft = llm.complete([{"role": "user", "content": task}])
    drafts = [draft]
    for _ in range(n):
        critique = llm.complete(
            [
                {
                    "role": "user",
                    "content": f"Task: {task}\n\nDraft:\n{draft}\n\n"
                    "List the concrete flaws in this draft. Be specific and brief.",
                }
            ]
        )
        draft = llm.complete(
            [
                {
                    "role": "user",
                    "content": f"Task: {task}\n\nDraft:\n{draft}\n\nCritique:\n{critique}\n\n"
                    "Rewrite the draft to fix every flaw. Return only the new draft.",
                }
            ]
        )
        drafts.append(draft)
    return ReflectionResult(draft, drafts)
