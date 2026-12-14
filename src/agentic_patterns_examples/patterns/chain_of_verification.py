"""Chain-of-verification: answer, check facts one by one, correct. Calls = 3 + q."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..llm import LLM


@dataclass
class VerificationResult:
    baseline: str
    questions: list[str]
    checks: list[str]
    answer: str


def _lines(text: str) -> list[str]:
    cleaned = (re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip() for line in text.splitlines())
    return [line for line in cleaned if line]


def run(llm: LLM, task: str, max_questions: int = 3) -> VerificationResult:
    baseline = llm.complete([{"role": "user", "content": task}])
    ask = (
        f"Question: {task}\nAnswer: {baseline}\n\nWrite up to {max_questions} short questions that "
        "would check the facts in this answer, one per line."
    )
    questions = _lines(llm.complete([{"role": "user", "content": ask}]))[:max_questions]
    # Each check sees only its own question, so the baseline's mistakes cannot leak in.
    checks = [llm.complete([{"role": "user", "content": q}]) for q in questions]
    findings = "\n".join(f"Q: {q}\nA: {c}" for q, c in zip(questions, checks, strict=True))
    final = (
        f"Question: {task}\nDraft answer: {baseline}\n\nVerification results:\n{findings}\n\n"
        "Write the final answer. Fix anything the verification contradicts."
    )
    return VerificationResult(
        baseline, questions, checks, llm.complete([{"role": "user", "content": final}])
    )
