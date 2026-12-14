from __future__ import annotations

import pytest

from agentic_patterns_examples.llm import CallCounter, ScriptedLLM
from agentic_patterns_examples.patterns import reflection


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_reflection_calls_equal_1_plus_2n(n: int) -> None:
    counter = CallCounter(ScriptedLLM([f"o{i}" for i in range(1 + 2 * n)]))
    result = reflection.run(counter, "t", n=n)
    assert counter.calls == 1 + 2 * n
    assert len(result.drafts) == n + 1


def test_reflection_returns_last_revision() -> None:
    result = reflection.run(ScriptedLLM(["d1", "flaws", "d2"]), "t", n=1)
    assert result.final == "d2"
