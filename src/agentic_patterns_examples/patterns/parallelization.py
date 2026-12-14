"""Parallelization: sectioning (different parts at once) and voting (same job, majority wins)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..llm import LLM


def sectioning(
    llm: LLM, task: str, sections: Sequence[str], max_workers: int = 4
) -> dict[str, str]:
    """One call per section, run concurrently. Calls = len(sections)."""

    def one(section: str) -> str:
        prompt = f"Task: {task}\n\nHandle only this part: {section}"
        return llm.complete([{"role": "user", "content": prompt}])

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return dict(zip(sections, pool.map(one, sections), strict=True))


@dataclass
class VoteResult:
    answer: str
    votes: dict[str, int]


def voting(llm: LLM, task: str, n: int = 3, max_workers: int = 4) -> VoteResult:
    """Ask `n` times at temperature 0.7 and return the most common answer. Calls = n."""

    def one(_: int) -> str:
        return llm.complete([{"role": "user", "content": task}], temperature=0.7)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        answers = list(pool.map(one, range(n)))
    tally = Counter(answer.strip().lower() for answer in answers)
    winner = tally.most_common(1)[0][0]
    original = next(answer for answer in answers if answer.strip().lower() == winner)
    return VoteResult(original.strip(), dict(tally))
