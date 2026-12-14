from __future__ import annotations

from agentic_patterns_examples.llm import FnLLM, ScriptedLLM
from agentic_patterns_examples.patterns import parallelization


def test_sectioning_maps_each_section_to_its_own_answer() -> None:
    llm = FnLLM(lambda m: "ans:" + m[-1]["content"].rsplit(": ", 1)[-1])
    result = parallelization.sectioning(llm, "t", ["a", "b", "c"])
    assert result == {"a": "ans:a", "b": "ans:b", "c": "ans:c"}


def test_parallel_voting_majority() -> None:
    llm = ScriptedLLM(["Yes", "no", " yes "])
    result = parallelization.voting(llm, "q", n=3)
    assert result.answer.lower() == "yes"
    assert result.votes == {"yes": 2, "no": 1}


def test_voting_uses_temperature() -> None:
    seen: list[float] = []

    class Spy:
        def complete(
            self,
            messages: list[dict[str, str]],
            *,
            temperature: float = 0.0,
            max_tokens: int | None = None,
        ) -> str:
            seen.append(temperature)
            return "a"

    parallelization.voting(Spy(), "q", n=2)
    assert seen == [0.7, 0.7]
