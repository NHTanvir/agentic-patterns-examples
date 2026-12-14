from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import evaluator_optimizer


def test_evaluator_optimizer_stops_at_pass() -> None:
    llm = ScriptedLLM(["v1", "FAIL: too long", "v2", "PASS", "unused"])
    result = evaluator_optimizer.run(llm, "t", "short")
    assert (result.output, result.passed, result.rounds) == ("v2", True, 2)
    assert len(llm.calls) == 4
    assert "too long" in llm.calls[2][0]["content"]


def test_evaluator_optimizer_gives_up_at_max_rounds() -> None:
    llm = ScriptedLLM(["v1", "FAIL: a", "v2", "FAIL: b", "v3"])
    result = evaluator_optimizer.run(llm, "t", "c", max_rounds=2)
    assert (result.output, result.passed) == ("v3", False)
    assert len(llm.calls) == 5
