from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import plan_and_execute


def test_plan_and_execute_runs_every_step() -> None:
    llm = ScriptedLLM(["1. a\n2. b", "ra", "rb"])
    result = plan_and_execute.run(llm, "t")
    assert result.results == [("a", "ra"), ("b", "rb")]
    assert (result.completed, result.replans) == (True, 0)


def test_plan_and_execute_replans_on_failure() -> None:
    llm = ScriptedLLM(["- a\n- b", "ra", "ERROR: no access", "- b2", "rb2"])
    result = plan_and_execute.run(llm, "t")
    assert [s for s, _ in result.results] == ["a", "b2"]
    assert (result.completed, result.replans) == (True, 1)
    assert "no access" in llm.calls[3][0]["content"]


def test_plan_and_execute_gives_up_after_max_replans() -> None:
    llm = ScriptedLLM(["- a", "ERROR x", "- a", "ERROR y"])
    result = plan_and_execute.run(llm, "t", max_replans=1)
    assert (result.completed, result.replans, result.results) == (False, 1, [])


def test_plan_and_execute_respects_max_steps() -> None:
    llm = ScriptedLLM(["- a\n- b\n- c", "ra", "rb"])
    result = plan_and_execute.run(llm, "t", max_steps=2)
    assert (len(result.results), result.completed) == (2, False)
