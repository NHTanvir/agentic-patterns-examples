from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import prompt_chaining


def test_prompt_chaining_runs_all_steps_and_passes_output_forward() -> None:
    llm = ScriptedLLM(["outline", "draft"])
    result = prompt_chaining.run(llm, "t", ["outline it", "write it"])
    assert (result.output, result.completed, result.steps_run) == ("draft", True, 2)
    assert "outline" in llm.calls[1][0]["content"]


def test_prompt_chaining_gate_stops_on_fail() -> None:
    llm = ScriptedLLM(["bad", "never"])
    result = prompt_chaining.run(llm, "t", ["a", "b"], gate=lambda text: text != "bad")
    assert (result.completed, result.steps_run) == (False, 1)
    assert len(llm.calls) == 1


def test_default_gate_rejects_empty_output() -> None:
    result = prompt_chaining.run(ScriptedLLM(["  ", "x"]), "t", ["a", "b"])
    assert not result.completed
