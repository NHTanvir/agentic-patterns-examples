from __future__ import annotations

from agentic_patterns_examples.llm import ScriptedLLM
from agentic_patterns_examples.patterns import react_loop
from agentic_patterns_examples.tools import Tool, calculator


def test_react_uses_tool_then_answers() -> None:
    llm = ScriptedLLM(
        [
            'I will compute. {"tool": "calculator", "input": "6 * 7"}',
            '{"answer": "42"}',
        ]
    )
    result = react_loop.run(llm, "6*7?", [calculator])
    assert (result.answer, result.steps, result.finished) == ("42", 2, True)
    assert llm.calls[1][-1]["content"] == "Observation: 42"


def test_react_tool_error_fed_back_and_max_steps() -> None:
    llm = ScriptedLLM(['{"tool": "calculator", "input": "import os"}'] * 3)
    result = react_loop.run(llm, "t", [calculator], max_steps=3)
    assert (result.answer, result.finished, result.steps) == (None, False, 3)
    assert llm.calls[1][-1]["content"].startswith("Observation: Error:")


def test_react_unknown_tool_and_bad_json_are_reported() -> None:
    llm = ScriptedLLM(['{"tool": "shell", "input": "ls"}', "no json here", '{"answer": "ok"}'])
    result = react_loop.run(llm, "t", [calculator])
    assert result.finished
    assert "unknown tool 'shell'" in llm.calls[1][-1]["content"]
    assert "one JSON object" in llm.calls[2][-1]["content"]


def test_react_tool_exception_is_caught() -> None:
    def boom(_: str) -> str:
        raise RuntimeError("kaput")

    llm = ScriptedLLM(['{"tool": "boom", "input": ""}', '{"answer": "x"}'])
    react_loop.run(llm, "t", [Tool("boom", "d", boom)])
    assert "Error: kaput" in llm.calls[1][-1]["content"]
