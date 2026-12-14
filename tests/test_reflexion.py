from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import reflexion


def test_reflexion_memory_in_retry_prompt() -> None:
    llm = ScriptedLLM(["bad", "check the units", "good"])
    result = reflexion.run(llm, "t", lambda a: (a == "good", "wrong units"))
    assert (result.answer, result.passed, result.attempts) == ("good", True, 2)
    assert "check the units" in llm.calls[2][0]["content"]
    assert result.memory == ["check the units"]


def test_reflexion_stops_after_max_attempts_without_extra_reflection() -> None:
    llm = ScriptedLLM(["a1", "l1", "a2", "l2", "a3"])
    result = reflexion.run(llm, "t", lambda a: (False, "no"), max_attempts=3)
    assert (result.passed, result.attempts, len(llm.calls)) == (False, 3, 5)


def test_reflexion_first_try_pass_costs_one_call() -> None:
    llm = ScriptedLLM(["ok"])
    assert reflexion.run(llm, "t", lambda a: (True, "")).attempts == 1
    assert len(llm.calls) == 1
