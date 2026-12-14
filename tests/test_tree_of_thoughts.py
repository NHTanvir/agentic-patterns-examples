from __future__ import annotations

from agentic_patterns_examples.llm import CallCounter, FnLLM
from agentic_patterns_examples.patterns import tree_of_thoughts


def test_tree_of_thoughts_width_depth_caps() -> None:
    proposals: list[int] = []

    def respond(messages: list[dict[str, str]]) -> str:
        prompt = messages[-1]["content"]
        if "Propose" in prompt:
            proposals.append(prompt.count("\n1. "))
            return "x\ny\nz\nw"
        return "7"

    counter = CallCounter(FnLLM(respond))
    result = tree_of_thoughts.run(counter, "t", width=2, depth=3)
    assert len(result.path) == 3
    assert counter.calls == (1 + 2) + 2 * (2 + 4)
    assert result.levels == 3


def test_tree_of_thoughts_prefers_higher_scores() -> None:
    def respond(messages: list[dict[str, str]]) -> str:
        prompt = messages[-1]["content"]
        if "Propose" in prompt:
            return "bad\ngood"
        return "2" if "bad" in prompt else "9"

    result = tree_of_thoughts.run(FnLLM(respond), "t", width=2, depth=2)
    assert result.path == ["good", "good"]
    assert result.score == 9.0


def test_score_without_a_number_is_zero() -> None:
    assert tree_of_thoughts._score("no idea") == 0.0
    assert tree_of_thoughts._score("42") == 10.0
